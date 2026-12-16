.PHONY: status phase0 phase1 phase2 phase3-sanity phase3-sweep phase4

status:
	@bjobs -w || true

phase0:
	bsub < jobs/00_build_nablamimic.lsf
	bsub < jobs/00_build_gvhmr_gmr.lsf

phase0-verify:
	bsub < jobs/00_verify_nablamimic.lsf

phase1:
	bsub < jobs/01_run_gvhmr.lsf

phase2:
	bsub < jobs/02_retarget_and_preview.lsf

phase3-sanity:
	bsub < jobs/03a_train_sanity.lsf

phase3-sweep:
	bsub < jobs/03b_train_seed0.lsf
	bsub < jobs/03b_train_seed1.lsf
	bsub < jobs/03b_train_seed2.lsf

phase4:
	bsub < jobs/04_eval_and_render.lsf
