#================================================================================================================#
#   Evaluation runner for leftover percentage predictions.
   
#   This module uses the project's `main_pipeline` to run the inference pipeline on
#   paired before/after images listed in a ground truth CSV. It collects predicted
#   waste percentages, computes absolute errors, and produces a summary CSV with
#   MAE and average inference time per model configuration.
#================================================================================================================#

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
from main import main_pipeline


class leftovers_percentage_evaluator:
    """Encapsulates evaluation logic over a test set.

    The evaluator expects a preprocessed test folder structure under
    `project_root/dataset/preprocess/test` containing `data_before` and
    `data_after` subfolders, and a ground truth CSV containing rows with
    columns `Image After Eaten` and `Food Left (%)`.
    """

    def __init__(self, project_root, ground_truth_file, pixel_ratio=0.03, depth_factor=3.0):
        """Initialize evaluator paths and parameters.

        Args:
            project_root: Repository root path.
            ground_truth_file: Filename of CSV with test image list and labels.
            pixel_ratio: Pixel-to-area scaling factor used by the pipeline.
            depth_factor: Depth scaling factor used by the pipeline.
        """
        self.project_root = project_root
        self.pixel_ratio = pixel_ratio
        self.depth_factor = depth_factor

        # Directories where test before/after images are located.
        self.before_dir = os.path.join(project_root, 'dataset/preprocess/test/data_before')
        self.after_dir = os.path.join(project_root, 'dataset/preprocess/test/data_after')
        self.ground_truth_path = os.path.join(project_root, 'dataset/preprocess/test', ground_truth_file)

        # Load ground-truth CSV used to iterate test samples.
        self.df_gt = pd.read_csv(self.ground_truth_path)
        self.all_results = []

    def _get_weight_path(self, backbone):
        """Return a default weights path for a given backbone.

        This helper currently maps known backbone names to hard-coded best
        checkpoint locations produced by training scripts. Update these
        paths if you use different folder names or checkpoints.
        """
        if backbone == 'resnet50':
            return os.path.join(self.project_root, 'model/resnet50/resnet50_fold4_best.pth')
        else:
            return os.path.join(self.project_root, 'model/resnet101/resnet101_fold3_best.pth')

    def _run_evaluation(self, backbones, depth_models, volume_method='integration'):
        """Run evaluation over combinations of mask backbones and depth models.

        Args:
            backbones: Iterable of backbone names (e.g. ['resnet50', 'resnet101']).
            depth_models: Iterable of (type, size) tuples for depth predictors.
            volume_method: Which volume estimation method to pass to pipeline.
        """
        for depth_type, depth_size in depth_models:
            for backbone in backbones:
                weight = self._get_weight_path(backbone)

                print(f"\n{'━'*40}")
                print(f"Testing: {backbone} | Depth: {depth_type}-{depth_size}")
                print(f"{'━'*40}")

                try:
                    # Instantiate the pipeline with configuration for this run.
                    pipeline = main_pipeline(
                        maskRCNN_backbone=backbone,
                        maskRCNN_weight=weight,
                        model_type=depth_type,
                        model_size=depth_size,
                        pixel_ratio=self.pixel_ratio,
                        depth_factor=self.depth_factor,
                    )
                except Exception as e:
                    print(f"[ERROR] Fail Initiation: {e}")
                    continue

                # Process all images listed in the ground truth CSV.
                self._process_images(pipeline, backbone, depth_type, depth_size, volume_method)

    def _process_images(self, pipeline, backbone, depth_type, depth_size, volume_method):
        """Iterate the test CSV, run pipeline on each pair, and collect metrics.

        The CSV is expected to have a column `Image After Eaten` which points to
        the filename in `data_after`. The corresponding before image is derived
        by replacing `_aft` with `_bef` in the filename.
        """
        results = []

        desc = f"{backbone[:5]}-{depth_type}"
        for _, row in tqdm(self.df_gt.iterrows(), total=len(self.df_gt), desc=desc):
            filename = row['Image After Eaten']
            waste_true = row['Food Left (%)']

            before_path = os.path.join(self.before_dir, filename.replace('_aft', '_bef'))
            after_path = os.path.join(self.after_dir, filename)

            try:
                out = pipeline._process_pair(
                    beforePath=before_path,
                    afterPath=after_path,
                    volumeMethod=volume_method,
                    visualized=False,
                )

                results.append({
                    'filename': filename,
                    'mask_backbone': backbone,
                    'depth_type': depth_type,
                    'depth_size': depth_size,
                    'waste_true': waste_true,
                    'waste_pred': out['waste_percentage'],
                    'abs_error': abs(out['waste_percentage'] - waste_true),
                    'inference_time': out['Execution Time'],
                })
            except Exception as e:
                # Log and skip individual failures to allow batch evaluation.
                print(f"Error on {filename}: {e}")
                continue

        if results:
            self.all_results.extend(results)
            mae = np.mean([r['abs_error'] for r in results])
            print(f"MAE: {mae:.2f} | Avg Time: {np.mean([r['inference_time'] for r in results]):.4f}s")

    def _save_summary(self, output_filename):
        """Save collected results to CSV and print a grouped summary.

        The function writes a detailed CSV (`wastePred_report_all.csv`) and a
        summarized CSV (grouped by backbone/depth) sorted by MAE.
        """
        if not self.all_results:
            print("No Data to be Saved")
            return

        df_all = pd.DataFrame(self.all_results)
        df_all.to_csv('wastePred_report_all.csv')

        summary = (
            df_all.groupby(['mask_backbone', 'depth_type', 'depth_size'])
            .agg(
                MAE=('abs_error', 'mean'),
                AvgTime=('inference_time', 'mean'),
                Samples=('filename', 'count'),
            )
            .reset_index()
            .sort_values(by='MAE')
        )

        summary.to_csv(output_filename, index=False)
        print("\n" + "━" * 40)
        print("FINAL SUMMARY (Sorted by MAE)")
        print(summary)
        print("━" * 40)


if __name__ == "__main__":
    # Compute project root and ensure it is on sys.path for local imports.
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
    sys.path.append(PROJECT_ROOT)

    # Define model combinations to evaluate.
    MODELS_TO_TEST = [
        ("midas", "large"),
        ('midas', 'hybrid'),
        ("depthanything_v2", "vits"),
        ("depthanything_v2", "vitb"),
        ("depthanything_v2", "vitl"),
        ("zoedepth", "zoe_n"),
        ("zoedepth", "zoe_k"),
        ("zoedepth", "zoe_nk"),
    ]
    BACKBONES = ["resnet50", "resnet101"]

    evaluator = leftovers_percentage_evaluator(PROJECT_ROOT, 'groundTruth.csv')
    evaluator._run_evaluation(BACKBONES, MODELS_TO_TEST)
    evaluator._save_summary("wastePred_final_report.csv")