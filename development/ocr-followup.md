# Preserved OCR development work

The native diagnostics implementation has no OCR dependency or active OCR setting.
`ocr-followup.patch` preserves the preceding OCR interface, settings, page-level
selection, alternate-text provenance, tests, and documentation for further work.
It is a draft, not a ready-to-commit implementation. Do not deploy or enable it.

Preview: `git apply --stat development/ocr-followup.patch`.
On the native diagnostics tree: `git apply --check development/ocr-followup.patch`.
After review, `git apply development/ocr-followup.patch` restores the OCR work.
The patch is intended for this native tree and may require rebasing after edits.

Before committing OCR: validate output quality, preserve typed errors across the
public parser subprocess boundary, enforce per-page time/pixel limits and engine
child cleanup, and test those behaviors through the public interface. No engine
is provisioned. The draft still contains the reviewed defects. Private-use
classification is corrected in the native module and is not reverted by the patch.

Keep these two development files out of the native diagnostics commit. Preserve
or transfer them before deleting any local development artifacts. Evaluation
results are an unrelated existing change and must also be staged separately.
