**Workspace cleanup complete — 11 September 2026**

The user approved the exact [70-entry inventory](../archive/cleanup_inventory.approved.json). Those entries now live under `archive/legacy_projects/`, retaining their relative layout. All **782 material files, totaling 3,052,445,694 bytes (about 2.84 GiB)**, passed SHA-256 comparison before and after the move. Recorded experiments, checkpoint contents, source snapshots and licenses were preserved.

The [relocation log](../archive/relocation_log.json) records each moved file and its hash. An additional 59 shared/support files were copied so the archive retains its original packaging, fixture, EBD dependencies, validation artifacts and project context. Shared CIFAR-10 data and both Python environments remain in the active workspace; the old MNIST cache is in the archive.

**Active workspace**

- `src/ebd_credit/` and its 15 component tests.
- The pinned `references/ebd_feedforward/` source archive.
- The two `runs/ebd_geometry_*` validations and their runner/auditor.
- The transfer proposal, assessment, experiment design and [implementation checklist](TRANSFER_IMPLEMENTATION_PLAN.md).
- Existing CPU/CUDA environments, requirement locks and CIFAR-10 data.

The installed project is now **`ebd-transfer`** in both environments. Package discovery includes only `ebd_credit`. The old `sbd-validity` installed metadata and SBD/CorInfoMax console entry points were removed from the active environments. The active test configuration no longer imports or defines legacy SBD fixtures.

**Verification**

| Check | Result |
| --- | --- |
| Active GPU suite | 15 passed |
| Active CPU suite | 12 passed; 3 original-source CUDA checks skipped |
| Preserved full GPU suite via the archive helper | 136 passed |
| Both active geometry artifact audits | Passed |
| Archived CorInfoMax source/configuration resume check | Passed; still paused at saved step 2,500 |
| Relocated material-file hashes | All 782 matched before/after the move |

See [verification details](../archive/verification.json) and the [recovery guide](../archive/README.md). The archive helper supplies the old import path to CLI subprocesses, preserving execution without adding legacy packages back into the active environment. Old manifests that embed absolute paths retain those strings; the recovery guide explains the required mapping for tools that directly open them.

The current EBD source comparison and geometry results are component checks. No new source pretraining, transfer experiment or resumed CorInfoMax training ran during cleanup.

**History and storage**

Generated caches were removed in the earlier scoped pass: 1,058 files / 29,937,352 bytes, recorded in the [cache log](../archive/cache_cleanup_20260911.json). Verification can regenerate caches. The previous README and test fixture were saved before editing.

The broad cleanup was initially rejected by automatic approval review. The user then approved the listed archive scope, and the move completed. The approval snapshot and completed inventory are both preserved.

Archiving on the same drive reorganizes files rather than reclaiming their space. The legacy archive is excluded from active packaging/testing and from future Git tracking; it remains local and should be backed up separately if long-term retention is required.
