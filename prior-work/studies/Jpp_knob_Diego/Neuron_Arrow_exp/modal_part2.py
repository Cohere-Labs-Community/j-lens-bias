# Runs part2_neurons_arrows.ipynb top to bottom on a Modal GPU and saves everything to the Modal Volume "part2-results".
#
# One-time setup (in a terminal, in the folder with this file and the notebook):
#   pip install modal
#   modal setup                                   # opens the browser to log in
#
# Start a run (you can close your computer afterwards):
#   modal run --detach modal_part2.py
#
# Watch progress: modal.com -> Apps -> part2-neurons-arrows -> Logs (each step's title appears as it starts)
# Download the results when it's done (from the folder with this file):
#   modal volume get part2-results part2_Qwen3.5-2B_run2 .
#   modal volume get part2-results part2_neurons_arrows_run2_with_outputs.ipynb .

import os, re, time
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")        # Modal's current way of building the machine's software
import modal

NOTEBOOK = "part2_neurons_arrows.ipynb"
vol = modal.Volume.from_name("part2-results", create_if_missing=True)   # Modal's cloud folder for the results

image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("transformers>=5.5", "accelerate", "datasets", "pandas", "matplotlib", "tqdm", "adjustText", "nbclient", "nbformat", "ipykernel",
                      "git+https://github.com/anthropics/jacobian-lens")
         .env({"ON_MODAL": "1"})                                        # tells the notebook to save to the Volume
         .add_local_file(NOTEBOOK, f"/root/{NOTEBOOK}"))

app = modal.App("part2-neurons-arrows", image=image)

@app.function(gpu="L4", volumes={"/results": vol}, timeout=8 * 3600, retries=2)   # L4 ≈ $0.74/h; a restart resumes from saved results
def run_notebook():
    import nbformat, nbclient
    nb = nbformat.read(f"/root/{NOTEBOOK}", as_version=4)
    run = re.search(r'RUN = "(\w+)"', "".join(c.source for c in nb.cells)).group(1)
    def show(cell, **_):                                                # each step's title, to the Logs page
        if cell.cell_type == "markdown" and cell.source.startswith("#"): print(time.strftime("%H:%M:%S"), cell.source.splitlines()[0], flush=True)
    try: nbclient.NotebookClient(nb, timeout=None, kernel_name="python3", on_cell_start=show).execute()
    finally:                                                            # keep the outputs even if a cell fails
        nbformat.write(nb, f"/results/{NOTEBOOK.replace('.ipynb', f'_{run}_with_outputs.ipynb')}"); vol.commit(); print("Finished.", flush=True)

@app.local_entrypoint()
def main():
    run_notebook.remote()
