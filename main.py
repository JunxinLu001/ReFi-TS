import time
import random
from collections import defaultdict
from sklearn.exceptions import UndefinedMetricWarning
from model import PatchEncoder
from train import train_model
from utils.data_preprocess import *
from utils.utils import *
from utils.evaluation import *
from utils.refi import (build_refi_bank, refi_anomaly_scores, refi_affinity_scores)
from utils.metrics import get_metrics

warnings.simplefilter("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class AnomalyDetection:
    def __init__(self, data_dir, output_dir=None, patch_size=64,
                 num_iters=None, lr=1e-4, batch_size=512, random_seed=2000, device=None, see_loss=False,
                 use_revin=False,
                 lambda_semantic=0.5, refi_neighbors=2, use_refi_score=True, refi_gamma=0.5,
                 use_affinity_score=True, affinity_gamma=0.5,
                 lambda_class=0.5, cls_temp=0.1, assign_temp=1.0, n_modes=10,lambda_svdd=0.01,lambda_argument=1,
                 descriptor_mode='raw',
                 refi_channel_agg='mean', file_name=None):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.patch_size = patch_size
        self.num_iters = num_iters
        self.lr = lr
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.device = device if device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.see_loss = see_loss
        self.use_revin = use_revin

        # REFI + CE innovation knobs
        self.lambda_semantic = lambda_semantic
        self.refi_neighbors = refi_neighbors
        self.use_refi_score = use_refi_score
        self.refi_gamma = refi_gamma
        self.use_affinity_score = use_affinity_score
        self.affinity_gamma = affinity_gamma

        self.lambda_class = lambda_class
        self.cls_temp = cls_temp
        self.assign_temp = assign_temp
        self.n_modes = n_modes
        self.lambda_svdd = lambda_svdd
        self.lambda_argument = lambda_argument
        self.descriptor_mode = descriptor_mode
        self.refi_channel_agg = refi_channel_agg
        self.file_name = file_name

        directory_name = os.path.basename(self.data_dir.rstrip('/'))

    def run(self):
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        torch.cuda.manual_seed_all(self.random_seed)

        self.dis_aurocs = []
        self.dis_auprcs = []
        self.dis_vuspr = []
        self.dis_vusroc = []
        self.dis_f1 = []
        self.dis_Rfl = []
        self.results_by_category = defaultdict(list)
        self.summary_rows = []

        current_idx = 1

        # Single-file mode: only process the specified file
        if self.file_name:
            file_list = [self.file_name]
        else:
            file_list = sorted(os.listdir(self.data_dir))

        total_csv_files = len(file_list)
        print(f"PaAno is running... (found {total_csv_files} files to detect)")

        for file_name in file_list:
            if not file_name.endswith('.csv'):
                print(f"Skipping file (not a .csv file): {file_name}")
                continue

            file_path = os.path.join(self.data_dir, file_name)
            print(f"\033[1m══ Running on file ({current_idx}/{total_csv_files})\033[0m : {file_name}")
            current_idx += 1

            train_data, train_labels, test_data, test_labels = load_and_split_data(file_path)
            if train_data.shape[0] > 30000:
                self.patch_size = self.patch_size * 2

            train_data = np.array(train_data, dtype=np.float32)
            test_data = np.array(test_data, dtype=np.float32)
            test_labels = np.array(test_labels, dtype=np.float32)

            train_mean = np.mean(train_data, axis=0, keepdims=True).astype(np.float32)
            train_std = np.std(train_data, axis=0, keepdims=True).astype(np.float32)
            train_std = np.where(train_std == 0.0, 1e-8, train_std)

            if not self.use_revin:
                train_data = (train_data - train_mean) / train_std
                test_data = (test_data - train_mean) / train_std

            full_data = np.concatenate([train_data, test_data], axis=0)
            full_labels = np.concatenate([train_labels, test_labels], axis=0)

            if full_data.ndim == 1:
                sliding_input = full_data.reshape(-1, 1)
            else:
                sliding_input = full_data[:, 0].reshape(-1, 1)

            slidingWindow = find_length_rank(sliding_input, rank=1)

            t0 = time.time()
            patch_creator = PatchCreator(L=self.patch_size, s=1, random_seed=self.random_seed)

            train_loader, test_loader, true_test_labels = patch_creator.create_dataloaders(
                train_data, full_data, full_labels, batch_size=self.batch_size)

            xb, _ = next(iter(train_loader))
            C = xb.shape[1]
            print(f"[init] inferred in_channels = {C}")
            model = PatchEncoder(in_channels=C, use_revin=self.use_revin,
                                 n_modes=self.n_modes,
                                 descriptor_mode=self.descriptor_mode).to(self.device)
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            train_ps = preprocess_to_patches(train_data, patch_size=self.patch_size, stride=1)

            train_refi_scaler, train_refi_std, svdd_centers, svdd_radii = train_model(
                model,
                train_loader,
                train_ps,
                self.device,
                num_iter=self.num_iters,
                lr=self.lr,
                lambda_semantic=self.lambda_semantic,
                refi_neighbors=self.refi_neighbors,
                refi_channel_agg=self.refi_channel_agg,
                lambda_class=self.lambda_class,
                cls_temp=self.cls_temp,
                assign_temp=self.assign_temp,
                n_modes=self.n_modes,
                lambda_svdd=self.lambda_svdd,
                lambda_argument=self.lambda_argument,
                initial_temperature=1.0,
                final_temperature=0.1,
                hard_negative_ratio=0.3,
                use_mixup=True,
                mixup_alpha=0.2,
                mixup_prob=0.5,
                label_smoothing=0.1
            )

            infer_t0 = time.time()
            model.svdd_centers[:svdd_centers.size(0)] = svdd_centers.to(self.device)
            model.svdd_radii[:svdd_radii.size(0)] = svdd_radii.to(self.device)

            memory_bank, _ = create_memory_bank(
                model, train_loader, self.device, num_cores=0.1)

            all_scores = calculate_lof_scores(
                model, test_loader, memory_bank, top_k=3, device=self.device)

            # calculate_anomaly_scores
            if self.use_refi_score or self.use_affinity_score:
                refi_bank, refi_scaler = build_refi_bank(
                    train_ps,
                    k_neighbors=self.refi_neighbors, num_cores=0.2)

                test_patches = preprocess_to_patches(full_data, patch_size=self.patch_size, stride=1)

                # Global REFI-KNN: "is this fingerprint globally rare?"
                if self.use_refi_score:
                    refi_scores = refi_anomaly_scores(
                        test_patches.to(self.device), refi_bank, refi_scaler,
                        k_neighbors=self.refi_neighbors, top_k=3,
                    )
                    all_scores = fuse_patch_scores(all_scores, refi_scores, gamma=self.refi_gamma)

                if self.use_affinity_score:
                    aff_scores = refi_affinity_scores(
                        test_patches.to(self.device), refi_scaler,
                        k_neighbors=self.refi_neighbors)
                    all_scores = fuse_patch_scores(all_scores, aff_scores, gamma=self.affinity_gamma)

            dist_scores = distribute_patch_scores_to_points(all_scores, patch_size=self.patch_size,
                                                            num_points=len(full_labels))
            print(f"    >> Anomaly detection completed. Calculating the score...")
            t1 = time.time()
            infer_time = t1 - infer_t0
            print(f"    >> Inference time: {infer_time:.4f}s")

            results = get_metrics(dist_scores, full_labels, slidingWindow=slidingWindow, pred=None, version='opt',
                                  thre=250)
            print(f"Calculating the score end")
            self.dis_aurocs.append(results['AUC-ROC'])
            self.dis_auprcs.append(results['AUC-PR'])
            self.dis_vuspr.append(results['VUS-PR'])
            self.dis_vusroc.append(results['VUS-ROC'])
            self.dis_f1.append(results['Standard-F1'])
            self.dis_Rfl.append(results['R-based-F1'])

            category = file_name.split('_')[1]
            self.results_by_category[category].append(results)

            print(f"    [Anomaly Detection Results]")
            print(f"    >> AUC-ROC: {results['AUC-ROC']:.4f}, AUC-PR: {results['AUC-PR']:.4f}, "
                  f"VUS-PR: {results['VUS-PR']:.4f}, VUS-ROC: {results['VUS-ROC']:.4f}, "
                  f"BestF1: {results['Standard-F1']:.4f}, RangeF1: {results['R-based-F1']:.4f}")

            # summary_rows
            if self.output_dir:
                row = {
                    'file': file_name,
                    'Category': category,
                    'Params': total_params,
                    'RunTime': infer_time,
                    'AUC-ROC': results['AUC-ROC'],
                    'AUC-PR': results['AUC-PR'],
                    'VUS-PR': results['VUS-PR'],
                    'VUS-ROC': results['VUS-ROC'],
                    'BestF1': results['Standard-F1'],
                    'RangeF1': results['R-based-F1']
                }
                self.summary_rows.append(row)

                os.makedirs(self.output_dir, exist_ok=True)
                summary_path = os.path.join(self.output_dir, 'summary_metrics.csv')
                write_header = not os.path.exists(summary_path)
                pd.DataFrame([row]).to_csv(summary_path, mode='a', header=write_header, index=False)

                scores_dir = os.path.join(self.output_dir, "Filewise_scores")
                os.makedirs(scores_dir, exist_ok=True)
                output_file_path = os.path.join(scores_dir, f"{file_name}_output.csv")

                df = pd.DataFrame({
                    'True Labels': full_labels,
                    'Anomaly scores': dist_scores,
                })
                df.to_csv(output_file_path, index=False)

                print(f"    >> Saved results to {output_file_path}")

        if self.file_name:
            return

        dist_auroc, dist_auprc, dist_vuspr, dist_vusroc, dist_F1, dist_RF1 = map(np.mean,
                                                                                 [self.dis_aurocs, self.dis_auprcs,
                                                                                  self.dis_vuspr, self.dis_vusroc,
                                                                                  self.dis_f1, self.dis_Rfl])
        print(
            f"PaAno's Averaged Final Results: AUROC={dist_auroc:.4f}, AUPRC={dist_auprc:.4f}, VUSPR={dist_vuspr:.4f}, VUSROC={dist_vusroc:.4f}, F1-Score={dist_F1:.4f}, RangeF1 = {dist_RF1:.4f} ")

        if self.output_dir and self.summary_rows:
            summary_df = pd.DataFrame(self.summary_rows)
            summary_df = pd.concat([summary_df, pd.DataFrame([{
                'file': 'AVERAGE',
                'AUC-ROC': float(dist_auroc),
                'AUC-PR': float(dist_auprc),
                'VUS-PR': float(dist_vuspr),
                'VUS-ROC': float(dist_vusroc),
                'BestF1': float(dist_F1),
                'RangeF1': float(dist_RF1),
            }])], ignore_index=True)

            summary_path = os.path.join(self.output_dir, 'summary_metrics.csv')
            summary_df.to_csv(summary_path, index=False)

            cat_df = (
                summary_df.groupby('Category').agg(
                    N=('file', 'count'),
                    AUC_ROC=('AUC-ROC', 'mean'),
                    AUC_PR=('AUC-PR', 'mean'),
                    VUS_PR=('VUS-PR', 'mean'),
                    VUS_ROC=('VUS-ROC', 'mean'),
                    BestF1=('BestF1', 'mean'),
                    RangeF1=('RangeF1', 'mean'),
                ).reset_index()
            )

            cat_df.to_csv(os.path.join(self.output_dir, 'categorical_metrics.csv'), index=False)
            print(f">> Saved summary metrics to {summary_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run PaAno Anomaly Detection")
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--patch_size', type=int, default=96)
    parser.add_argument('--num_iters', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--see_loss', dest='see_loss', action='store_true')
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--use_revin', action='store_true', help='Use RevIN')
    parser.add_argument('--lambda_semantic', type=float, default=0.5,
                        help='weight of the CE-style REFI alignment loss (0 disables)')
    parser.add_argument('--refi_neighbors', type=int, default=4,
                        help='temporal neighbours per side for REFI (non-overlapping)')
    parser.add_argument('--use_refi_score', type=bool,
                        default=True, help='fuse REFI-space (global KNN) score at inference')
    parser.add_argument('--refi_gamma', type=float, default=0.95,
                        help='weight of the REFI global-KNN score in late fusion')
    parser.add_argument('--use_affinity_score', type=bool,
                        default=True, help='fuse REFI-affinity (local consistency) score at inference')
    parser.add_argument('--affinity_gamma', type=float, default=0.5,
                        help='weight of the REFI-affinity score in late fusion')
    parser.add_argument('--lambda_class', type=float, default=0.5,
                        help='weight of the CE-GZSL class-level comparator loss (0 disables)')
    parser.add_argument('--assign_temp', type=float, default=1.0,
                        help='softness of the soft prototype-assignment target (smaller=sharper)')
    parser.add_argument('--cls_temp', type=float, default=0.1,
                        help='temperature for the comparator relevance softmax')
    parser.add_argument('--n_modes', type=int, default=10,
                        help='number of normal-behaviour modes (KMeans on REFI) = classes')
    parser.add_argument('--lambda_svdd', type=float, default=0.01,
                    help='weight of SVDD loss (0 disables)')
    parser.add_argument('--lambda_argument', type=float, default=1,
                    help='weight of argument loss (0 disables)')
    parser.add_argument('--descriptor_mode', type=str, default='raw',
                        choices=['raw', 'proj'],
                        help="A/B ablation for comparator descriptors: "
                             "'raw' (B, raw REFI centre) / 'proj' (A, semantic-projected centre)")
    parser.add_argument('--refi_channel_agg', type=str, default='mean',
                        choices=['mean', 'max', 'absmax'],
                        help="channel agg for REFI: 'mean' (default) / 'max' / 'absmax'")
    parser.add_argument('--file_name', type=str, default=None,
                        help='process a single CSV file (basename only); omit to process all files')

    args = parser.parse_args()

    experiment = AnomalyDetection(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        num_iters=args.num_iters,
        batch_size=args.batch_size,
        lr=args.lr,
        see_loss=args.see_loss,
        random_seed=args.seed,
        use_revin=args.use_revin,
        lambda_semantic=args.lambda_semantic,
        refi_neighbors=args.refi_neighbors,
        use_refi_score=args.use_refi_score,
        refi_gamma=args.refi_gamma,
        use_affinity_score=args.use_affinity_score,
        affinity_gamma=args.affinity_gamma,
        lambda_class=args.lambda_class,
        cls_temp=args.cls_temp,
        assign_temp=args.assign_temp,
        n_modes=args.n_modes,
        lambda_svdd=args.lambda_svdd,
        lambda_argument=args.lambda_argument,
        descriptor_mode=args.descriptor_mode,
        refi_channel_agg=args.refi_channel_agg,
        file_name=args.file_name,
    )
    experiment.run()