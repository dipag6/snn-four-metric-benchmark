# Running the Colab jobs when Google Drive is full

You do not need to delete anything. A full Drive only stops Colab *writing* to it, and it
can still *read* the old checkpoints there. The `noDrive` notebooks write nothing to Drive:
- the code comes from GitHub;
- new results stay on the Colab disk;
- every run ends by downloading its results to your computer as a small zip.

## 1. Put the notebook on GitHub (5 minutes, no git needed)

1. Open github.com/dipag6/snn-four-metric-benchmark and choose **Add file ▸ Upload files**.
2. Drag in `MR604_Tier2_A_CIFAR_L4_noDrive.ipynb`. Add `PREDICTIONS.md` too: committing it
   before the runs gives the predictions a public date.
3. Under *Commit changes*, choose **Create a new branch for this commit**, name the branch
   `tier2-experiments`, and click **Propose changes**. Ignore the pull-request page that
   follows. Do not merge into `main`, which stays at v1.0.

## 2. Open it in Colab

Open this link:

    https://colab.research.google.com/github/dipag6/snn-four-metric-benchmark/blob/tier2-experiments/MR604_Tier2_A_CIFAR_L4_noDrive.ipynb

Or, in Colab, go to **File ▸ Open notebook ▸ GitHub**, paste the repository address and pick
the branch.

Then set **Runtime ▸ Change runtime type ▸ L4 GPU**.

## 3. Run it

1. Run sections 1 to 3 once. Allow Drive access when asked: Drive is only read.
2. Run the job cells in order. They take about 40 minutes (A), about 30 minutes (B), then six
   C cells totalling about 12 hours.
3. Each run downloads `results_v1_1_<job>.zip`. If the browser asks whether to allow multiple
   downloads, allow it.

## 4. The one thing to watch

Until a zip has downloaded, the Colab disk holds the only copy.
- **Closed tab:** fine.
- **Recycled runtime** (the 12-hour cap or a long idle): the Colab disk is wiped. Run
  sections 1 to 3 again and carry on with the next cell you have not finished. Only the run that
  was in progress is lost; the longest is about 3 h 20 for a T = 16 run.

If you can free about 1 GB on Drive, the original notebook (`MR604_Tier2_A_CIFAR_L4.ipynb`)
is safer for the 12-hour job, because it copies checkpoints to Drive every 10 minutes. That
is optional.

## 5. Afterwards

The newest zip contains everything. Either put the zips in
`D:\Claude_Final_Journal_Edit\07_Experiments_Tier2\results\` or attach them in the chat,
then tell me. I will check every record against `PREDICTIONS.md`.

If the RTX 5070 laptop is not free for the MNIST-family jobs, `MR604_Tier2_B_MNISTfamily_noDrive.ipynb`
works the same way. Upload it to the same branch and open it with the same link, changing
the file name.
