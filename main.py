"""Object-oriented entry point for the Affective Dyna-Q GridWorld simulator.

Provides ConfigManager for loading/discovering .cfg files and SimulatorApp for
orchestrating single-experiment or batch (--all / --exclude) runs in Headless
or Pygame GUI mode.
"""

import argparse
import configparser
import os
import sys
import traceback
from typing import Any, Dict, List, Optional


class ConfigManager:
    """Manages configuration parsing, recursive discovery, and exclusion filtering."""

    @staticmethod
    def load(config_path: str) -> Dict[str, Dict[str, Any]]:
        """Parse an INI-style .cfg file into a nested dictionary.

        Args:
            config_path (str): Path to the .cfg file.

        Returns:
            Dict[str, Dict[str, Any]]: Parsed sections and key-value pairs.

        Raises:
            FileNotFoundError: If config_path does not exist.
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
        parser.read(config_path, encoding="utf-8")

        config: Dict[str, Dict[str, Any]] = {}
        for section in parser.sections():
            config[section] = {}
            for key, value in parser.items(section):
                val_clean = value.strip().strip("'\"")
                if key == "seeds" and val_clean.startswith("[") and val_clean.endswith("]"):
                    inner = val_clean[1:-1].strip()
                    config[section][key] = [
                        int(s.strip()) for s in inner.split(",") if s.strip()
                    ]
                else:
                    config[section][key] = val_clean
        return config

    @staticmethod
    def discover(target_path: str = "settings") -> List[str]:
        """Recursively discover all .cfg files in target_path sorted alphabetically."""
        if os.path.isfile(target_path):
            return [target_path] if target_path.endswith(".cfg") else []
        if not os.path.isdir(target_path):
            return []

        cfg_files: List[str] = []
        for root, _, files in os.walk(target_path):
            for filename in sorted(files):
                if filename.endswith(".cfg") and not filename.startswith("."):
                    cfg_files.append(os.path.join(root, filename))
        return sorted(cfg_files)

    @staticmethod
    def is_excluded(file_path: str, exclude_patterns: List[str]) -> bool:
        """Check whether file_path matches any user-specified exclusion pattern."""
        if not exclude_patterns:
            return False

        abs_file = os.path.abspath(file_path)
        norm_file = os.path.normpath(file_path)
        base_file = os.path.basename(file_path)
        stem_file = os.path.splitext(base_file)[0]

        for item in exclude_patterns:
            for sub_item in item.split(","):
                pattern = sub_item.strip()
                if not pattern:
                    continue

                abs_pat = os.path.abspath(pattern)
                norm_pat = os.path.normpath(pattern)
                base_pat = os.path.basename(pattern)
                stem_pat = os.path.splitext(base_pat)[0]

                if abs_file == abs_pat:
                    return True
                if norm_file == norm_pat or norm_file.endswith(os.sep + norm_pat):
                    return True
                if base_file == base_pat or stem_file == stem_pat:
                    return True
        return False


class SimulatorApp:
    """Command-line application controller for the Affective Dyna-Q Simulator."""

    def __init__(self, argv: Optional[List[str]] = None) -> None:
        """Initialize CLI parser and optional argument list."""
        self.argv = argv
        self.config_manager = ConfigManager()
        self.parser = self._build_arg_parser()

    @staticmethod
    def _build_arg_parser() -> argparse.ArgumentParser:
        """Construct the CLI ArgumentParser."""
        parser = argparse.ArgumentParser(
            description="Affective Dyna-Q GridWorld Reinforcement Learning Simulator"
        )
        parser.add_argument(
            "config",
            nargs="?",
            default=None,
            help="Path to .cfg configuration file or directory (default: settings/default.cfg)",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            help="Execute all configuration files (.cfg) in settings/ sequentially",
        )
        parser.add_argument(
            "-e",
            "--exclude",
            nargs="+",
            default=[],
            help="Exclude one or more configuration files (e.g. --exclude default.cfg)",
        )
        parser.add_argument(
            "--headless",
            action="store_true",
            help="Execute in headless CLI mode (terminal benchmark without GUI)",
        )
        parser.add_argument(
            "--gui",
            action="store_true",
            help="Execute in graphical user interface mode (Pygame viewer)",
        )
        parser.add_argument(
            "--config",
            dest="config_flag",
            type=str,
            default=None,
            help="Alternative flag to specify .cfg file or directory path",
        )
        return parser

    def _execute_config(self, config_path: str, mode: str) -> bool:
        """Load a single .cfg file and run it using GuiRunner or HeadlessRunner."""
        print(f"\nLoading configuration from: {config_path}")
        try:
            config = self.config_manager.load(config_path)
        except Exception as exc:
            print(f"Error parsing configuration file '{config_path}': {exc}")
            return False

        try:
            if mode == "gui":
                from src.ui.gui import GuiRunner

                GuiRunner(config).run()
            else:
                from src.ui.headless import HeadlessRunner

                HeadlessRunner(config).run()
            return True
        except Exception as exc:
            print(f"Error executing experiment for '{config_path}': {exc}")
            traceback.print_exc()
            return False

    @staticmethod
    def _resolve_mode(args: argparse.Namespace) -> str:
        """Determine execution mode ('headless' or 'gui') from CLI flags."""
        if args.headless:
            return "headless"
        if args.gui:
            return "gui"
        if args.all:
            return "headless"
        return "gui"

    def _run_batch(self, args: argparse.Namespace, mode: str) -> int:
        """Execute all discovered .cfg files sequentially while respecting --exclude."""
        target_path = args.config or args.config_flag or "settings"
        if os.path.isfile(target_path):
            target_path = os.path.dirname(target_path) or "settings"

        discovered = self.config_manager.discover(target_path)
        if not discovered:
            print(f"Error: No .cfg configuration files found in '{target_path}'.")
            return 1

        excluded = [f for f in discovered if self.config_manager.is_excluded(f, args.exclude)]
        queue = [f for f in discovered if not self.config_manager.is_excluded(f, args.exclude)]

        print("=" * 75)
        print(
            f"BATCH EXECUTION (--all): Found {len(discovered)} file(s) "
            f"| Excluded: {len(excluded)} | To Run: {len(queue)}"
        )
        print(f"Target Directory: {target_path}")
        print(f"Execution Mode:   {mode.upper()}")
        if excluded:
            print("-" * 75)
            print(f"Excluded File(s) via --exclude ({len(excluded)}):")
            for ex in excluded:
                print(f"  [–] {ex}")
        print("=" * 75)

        if not queue:
            print("Notice: All configuration files were excluded. Nothing to execute.")
            return 0

        print(f"Execution Queue ({len(queue)} file(s)):")
        for idx, cfg_f in enumerate(queue, 1):
            print(f"  {idx}. {cfg_f}")
        print("=" * 75)

        results: Dict[str, bool] = {}
        for idx, cfg_f in enumerate(queue, 1):
            print("\n" + "#" * 75)
            print(f"[{idx}/{len(queue)}] EXECUTING: {cfg_f}")
            print("#" * 75)
            results[cfg_f] = self._execute_config(cfg_f, mode=mode)

        succeeded = [f for f, ok in results.items() if ok]
        failed = [f for f, ok in results.items() if not ok]

        print("\n" + "=" * 75)
        print("BATCH EXECUTION SUMMARY (--all)")
        print(f"Total: {len(queue)} | Succeeded: {len(succeeded)} | Failed: {len(failed)}")
        print("=" * 75)
        for f in succeeded:
            print(f"  [✓] {f}")
        for f in failed:
            print(f"  [✗] {f} (FAILED)")
        for f in excluded:
            print(f"  [–] {f} (EXCLUDED)")
        print("=" * 75)

        return 1 if failed else 0

    def run(self) -> int:
        """Parse CLI arguments and execute single or batch simulations."""
        args = self.parser.parse_args(self.argv)
        mode = self._resolve_mode(args)

        if args.all:
            return self._run_batch(args, mode)

        config_path = args.config or args.config_flag or "settings/default.cfg"
        if os.path.isdir(config_path):
            print(f"Notice: '{config_path}' is a directory.")
            print(f"To run all configs in it, use: python3 main.py --all {config_path}")
            return 1

        if self.config_manager.is_excluded(config_path, args.exclude):
            print(f"Notice: '{config_path}' is excluded by --exclude. Skipping execution.")
            return 0

        if not (args.headless or args.gui or args.config or args.config_flag):
            try:
                peek = self.config_manager.load(config_path)
                mode = str(peek.get("system", {}).get("mode", "gui")).strip().lower()
            except Exception:
                mode = "gui"

        return 0 if self._execute_config(config_path, mode=mode) else 1


def main() -> None:
    """CLI entry point."""
    sys.exit(SimulatorApp().run())


if __name__ == "__main__":
    main()
