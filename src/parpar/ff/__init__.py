"""FF (final fit, release ff-r<N>): the frozen submission system Qwen2.5-7B-Instruct 4-bit + XLM-R-large ban_tagger.

ff_fit  (before the test release): fit the tagger on all labelled data (seed 42), upload it to the private HF repo,
         verify the upload, then rehearse the complete test-time path on train/trial sentences.
ff_test (after the test release): download the tagger, read the blind test, decode, write and validate the
         submission. See configs/ff_fit.json, configs/ff_test.json and docs/FF_TEST_DAY.md."""
