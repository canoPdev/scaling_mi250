# Campaign scaling_mi250 (canoP studio)

Git repository of the campaign, kept by canoP studio: each launch of a run makes a commit in it.

Versioned:

- `physics/`: the physics of the campaign, all the Python files compiled by pykokkos when the runs
  are launched. Copied from the canoP sources when the campaign was made: the physics of the
  campaign is changed here, not in the canoP sources.
- `workspace/<id>/`: the ini of each run, its view (`canoP_view.py`, `canoP_fields.py`), its signac
  state point and job document (`signac_statepoint.json`, `signac_job_document.json`).
- `analysis.py` (Analysis tab), the signac-flow project (`project.py`, `templates/`),
  `.signac/config` and `signac_project_document.json` (base ini, sweep, settings of the last
  submission).

Not versioned: the outputs and logs of the runs, `workspace/<id>/canoP_physics/`.

## A launch

1. If `physics/` changed since the previous launch, a commit "physics: ...".
2. At the top of the ini of the run, `# [canoP studio]` lines: the commit of canoP (that of the
   build of the executable) and the commit of the physics (in this repository).
3. The physics of that commit is copied into `workspace/<id>/canoP_physics/`; the job reads it
   through the variable `CANOP_PHYSICS_DIR`. Changing `physics/` afterwards does not change a run
   already launched.
4. A commit "launch: ...": the inis, views and documents.

The signac document of each run (`signac_job_document.json`) also keeps both commits (`canop`,
`physics`).

## Reproduce

1. canoP at the commit written in the ini of the run, built by the studio:

       git clone <canoP repository> canoP
       git -C canoP checkout <canoP commit>
       git -C canoP submodule update --init --recursive

2. This repository in the campaigns of that canoP (the directory `_campaigns` next to the build
   directory, `_build` by default):

       git clone <this repository> canoP/_campaigns/scaling_mi250

   For the physics of an older launch: `git checkout <commit>`, then a branch
   (`git switch -c reproduction`). The studio does not launch from a detached commit.
3. In the studio, campaign scaling_mi250: "Prepare again" sets the submitted runs that have no files
   (those of the clone) back to prepared, then "Launch the prepared runs". A single run: Run tab,
   "Run".
