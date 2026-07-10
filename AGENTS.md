# AGENTS.md

## Project environment

This project has a remote Windows development server.

* SSH host alias: `b712`
* Remote repository: `E:\LXH\SpatialSynchronization`
* Remote operating system: Windows
* Remote command shell: PowerShell
* Codex runs locally. Do not attempt to install Codex on the server.

## Remote access

Access the server only through the existing SSH alias:

```powershell
ssh b712
```

Run commands inside the remote repository using:

```powershell
ssh b712 powershell -NoProfile -NonInteractive -Command "Set-Location -LiteralPath 'E:\LXH\SpatialSynchronization'; <COMMAND>"
```

Example:

```powershell
ssh b712 powershell -NoProfile -NonInteractive -Command "Set-Location -LiteralPath 'E:\LXH\SpatialSynchronization'; git status"
```

Use single quotes around Windows paths inside the remote PowerShell command.

## Working procedure

1. Inspect the relevant source code and documentation before changing anything.
2. Run `git status` before making changes.
3. Prefer editing the local clone and transferring changes through Git.
4. Use the remote server for builds, tests, simulations, and other resource-intensive tasks.
5. Run the relevant tests after making changes.
6. Report:

   * files changed;
   * commands executed;
   * test results;
   * unresolved problems.

## Remote safety rules

Do not:

* modify files outside `E:\LXH\SpatialSynchronization`;
* change SSH configuration or credentials;
* modify Windows accounts, services, firewall rules, or system settings;
* restart or shut down the server;
* stop existing simulations or training tasks;
* install global software or packages;
* run `git reset --hard`, `git clean`, force pushes, or destructive deletion commands;
* commit or push changes unless explicitly requested.

Ask for approval before performing an operation that could interrupt another user’s task or overwrite existing work.

## Git precautions

Before updating the remote repository, run:

```powershell
git status --short
git branch --show-current
```

Do not pull, switch branches, or overwrite files when the remote working tree contains uncommitted changes.

Prefer this deployment sequence:

```text
local edit → local test → commit → push → remote pull → remote test
```

## Plotting requirements

When adding or modifying experiment figures, follow these rules:

* Add two separate box plots for the scene-geometry experiment:
  * rotation error across different scenes, using `rotation_error_deg`;
  * translation error across different scenes, using `translation_error_mm`.
* Use a square 1:1 figure aspect ratio for both box plots.
* Use SimHei for Chinese text and Times New Roman for English text and numbers.
* Use 18 pt text for titles, axis labels, tick labels, and other visible annotations unless a specific figure requires a larger title.
* Do not display a legend in either box plot.
* Use blue for the rotation-error box plot and orange for the translation-error box plot. Apply the specified color consistently to boxes, whiskers, caps, medians, and outliers while keeping the figure readable.
* Keep units explicit: rotation error in degrees and translation error in millimetres.
* Save publication-quality PNG files at 300 dpi with tight bounding boxes.
* Verify that the requested fonts are available in the execution environment. Do not silently substitute another font; report missing-font limitations in the final task summary.

## Verification

A task is complete only when:

* the requested change is implemented;
* relevant tests or simulations have been run;
* the final Git status is reported;
* any generated outputs are identified;
* failures and unverified assumptions are clearly stated.
