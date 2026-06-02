"""CLI entrypoint for the image_to_mesh evaluation tools.

Provides two subcommands:
- single: run a single-case projection/overlay using existing helpers
- batch: run the existing batch pipeline (thin wrapper around BEV_refine_evaluation.main)
"""
import argparse
import sys


def _single(args):
    from evaluation.image_to_mesh.pipeline.runner import run_single_case
    run_single_case(
        bev_npz_path=args.bev_npz,
        image_path=args.image,
        out_path=args.out,
    )


def _batch(args):
    from evaluation.image_to_mesh.BEV_refine_evaluation import main
    from evaluation.image_to_mesh.config import BEVRefineConfig

    cfg = BEVRefineConfig.from_yaml(args.config, run_name=args.run_name)
    main(run_name=cfg.run_name)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="image_to_mesh")
    sub = parser.add_subparsers(dest="cmd")

    p_single = sub.add_parser("single", help="Run single-case projection/overlay")
    p_single.add_argument("--bev-npz", dest="bev_npz", required=True)
    p_single.add_argument("--image", dest="image", required=True)
    p_single.add_argument("--out", dest="out", required=True)
    p_single.set_defaults(func=_single)

    p_single_ref = sub.add_parser("single-refine", help="Run full refinement for one dataset frame")
    p_single_ref.add_argument("--pair", required=True)
    p_single_ref.add_argument("--cat", required=True)
    p_single_ref.add_argument("--cam", required=True, type=int)
    p_single_ref.add_argument("--frame", required=True)
    p_single_ref.add_argument("--lprior", required=False, type=float, default=None)
    p_single_ref.add_argument("--run-name", dest="run_name", default=None)
    p_single_ref.add_argument("--config", dest="config", default=None)
    p_single_ref.add_argument("--out-dir", dest="out_dir", default=None)
    p_single_ref.add_argument("--device", dest="device", default=None)
    p_single_ref.add_argument("--debug", action="store_true")
    
    def _single_refine(args):
        from evaluation.image_to_mesh.pipeline.runner import run_single_refinement
        from evaluation.image_to_mesh.config import BEVRefineConfig

        cfg = BEVRefineConfig.from_yaml(args.config, run_name=args.run_name)
        run_single_refinement(
            pair=args.pair,
            category=args.cat,
            cam_id=args.cam,
            frame_id=args.frame,
            lambda_prior=args.lprior if args.lprior is not None else cfg.lambda_priors[0],
            cfg=cfg,
            out_dir_override=args.out_dir,
            device_str=args.device,
            debug=args.debug,
        )

    p_single_ref.set_defaults(func=_single_refine)

    p_batch = sub.add_parser("batch", help="Run batch BEV refinement pipeline")
    p_batch.add_argument("--run-name", dest="run_name", default=None)
    p_batch.add_argument("--config", dest="config", default=None)
    p_batch.set_defaults(func=_batch)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
