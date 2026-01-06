"""
Track optimizer - orchestrates the full optimization pipeline.
"""

import pandas as pd
from pathlib import Path
from typing import Dict

from .config import OptimizationConfig
from .track_consolidator import TrackConsolidator


class TrackOptimizer:
    """
    Main orchestrator for track optimization pipeline.

    Coordinates track consolidation, smoothing, interpolation,
    outlier detection, and validation.
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.consolidator = TrackConsolidator(config.consolidation)

    def run(self) -> pd.DataFrame:
        """
        Execute full optimization pipeline.

        Returns:
            Optimized DataFrame
        """
        print("Loading tracking data...")
        df_original = pd.read_csv(self.config.input.csv_path)
        df = df_original.copy()

        print(f"  Loaded {len(df)} frames")

        print("\nStep 1/5: Consolidating tracks...")
        df, consolidation_map = self.consolidator.consolidate(df)

        unique_old_ids = len(set(consolidation_map.keys()))
        unique_new_ids = len(set(consolidation_map.values()))

        print(f"  Consolidated {unique_old_ids} IDs → {unique_new_ids} players")
        print(f"  Consolidation map:")
        for old_id, new_id in sorted(consolidation_map.items()):
            if old_id != new_id:
                print(f"    ID {old_id} → ID {new_id}")

        print("\nStep 2/5: Detecting outliers...")
        print("  Skipped (not yet implemented)")

        print("\nStep 3/5: Interpolating gaps...")
        if self.config.interpolation.enabled:
            print("  Skipped (not yet implemented)")
        else:
            print("  Disabled")

        print("\nStep 4/5: Smoothing trajectories...")
        if self.config.smoothing.enabled:
            print("  Skipped (not yet implemented)")
        else:
            print("  Disabled")

        print("\nStep 5/5: Validating results...")
        print("  Skipped (not yet implemented)")

        # Save outputs
        print(f"\nSaving optimized CSV to {self.config.output.csv_path}...")
        output_path = Path(self.config.output.csv_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.config.output.csv_path, index=False)

        print(f"Generating report at {self.config.output.report_path}...")
        self._generate_basic_report(df_original, df, consolidation_map)

        return df

    def preview_consolidation(self) -> Dict[int, int]:
        """
        Dry-run mode: show consolidation map without saving.

        Returns:
            Consolidation map {old_id → new_id}
        """
        df = pd.read_csv(self.config.input.csv_path)
        _, consolidation_map = self.consolidator.consolidate(df)
        return consolidation_map

    def generate_report_only(self):
        """Generate comparison report from existing optimized CSV"""
        print("Loading original tracking data...")
        df_original = pd.read_csv(self.config.input.csv_path)

        print("Loading optimized tracking data...")
        df_optimized = pd.read_csv(self.config.output.csv_path)

        print("Generating report...")
        self._generate_basic_report(df_original, df_optimized, {})

        print(f"Report saved to {self.config.output.report_path}")

    def _generate_basic_report(self, df_original: pd.DataFrame, df_optimized: pd.DataFrame, consolidation_map: Dict[int, int]):
        """
        Generate a basic comparison report.

        Args:
            df_original: Original DataFrame
            df_optimized: Optimized DataFrame
            consolidation_map: ID consolidation mapping
        """
        from .track_consolidator import extract_player_ids

        report_path = Path(self.config.output.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, 'w') as f:
            f.write("# Player Tracking Optimization Report\n\n")
            f.write(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Summary
            f.write("## Summary\n\n")

            original_ids = extract_player_ids(df_original)
            optimized_ids = extract_player_ids(df_optimized)

            f.write(f"- **Original track count**: {len(original_ids)}\n")
            f.write(f"- **Optimized track count**: {len(optimized_ids)}\n")
            f.write(f"- **Reduction**: {len(original_ids) - len(optimized_ids)} IDs ({100 * (len(original_ids) - len(optimized_ids)) / len(original_ids):.1f}%)\n\n")

            # Track consolidation details
            if consolidation_map:
                f.write("## Track Consolidation\n\n")

                # Group by new ID
                from collections import defaultdict
                new_id_groups = defaultdict(list)
                for old_id, new_id in consolidation_map.items():
                    new_id_groups[new_id].append(old_id)

                for new_id, old_ids in sorted(new_id_groups.items()):
                    if len(old_ids) == 1:
                        f.write(f"- **Player {new_id}**: No merge (ID {old_ids[0]})\n")
                    else:
                        merged_str = " + ".join([f"ID {oid}" for oid in old_ids])
                        f.write(f"- **Player {new_id}**: {merged_str}\n")

            f.write("\n---\n\n")
            f.write("*Generated by padel_cv_pipeline post-processing optimization*\n")

        print(f"  Report saved to {report_path}")
