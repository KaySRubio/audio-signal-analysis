"""
How to run:
1. Open sagemaker
2. Go to jupyter lab
3. Find an space with speech-examples repo in it
4. Copy this program into examples/nemo_engine
5. Run these commands in terminal to set up:
  git status
  git checkout main
  git pull origin main
  cd speech-examples
  ./nemo/install.sh
  ./scripts/setup_nemo.sh
  source .venv/bin/activate
  pip install jiwer soundfile boto3
  ./scripts/setup.sh
  ./scripts/download_nemo_model_s3.sh
  pip install -e '.[notebooks]'
6. Pick another file that this program will run and make sure it's pre-reqs are all set up
7. Create a .csv file for input. It may include the following columns (depending on the subprogram to be run):
    filename
    manual_transcription
    silero_timestamps
8. Save input file in assets/csv/
8. In the code below, modify the name of the program you want to run and modify arguments as needed
9. Add the lta flag to run with lta
10. Run in terminal (modify input filename as needed)
    python examples/nemo_engine/vad_processing_many_files.py --inputfile "input_vcca_lower_volume.csv"
"""

import subprocess
import pandas as pd
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputfile", type=str, default=None)
    parser.add_argument("--lta", type=str, default="False")
    args = parser.parse_args()
    inputfile = args.inputfile
    lta = args.lta
    input_filepath = f"assets/csv/{inputfile}"

    df = pd.read_csv(input_filepath)

    errors = []

    for _, row in df.iterrows():
        print(f"Processing {row['filename']}")

        result = subprocess.run(
            [
                "python",
                # program path here, e.g., "examples/nemo_engine/vad_processing.py",
                "--filename",
                str(row["filename"]),
                "--manualtranscription",
                str(row["manual_transcription"]),
                "--silero_timestamps",  # update this arg depending on the subprocess
                str(
                    row["silero_timestamps"]
                ),  # update this arg depending on the subprocess
                # "--lta", # Turn this on to run on LTA files
                # True
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"Error on {row['filename']}: {result.stderr}")
            errors.append(row["filename"])
        else:
            print(f"Done: {row['filename']}")

    if errors:
        print("Errors occurred for the following files: " + ", ".join(errors))
