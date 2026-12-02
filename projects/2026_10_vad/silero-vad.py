# Runs silero-vad on a single file and write data to a csv file
# python silero-vad.py --filename 171174029 --directory ../../data/audio/VCCA/vcca_full_wav/ --outputfile output1.csv
# OR
# print timestamps to the terminal
# python silero-vad.py --filename 171174029 --directory ../data/audio/VCCA/vcca_full_wav/

import numpy as np
import torch
import argparse
import pandas as pd
import time

# file_num = "161037254"
# filepath = f"../data/audio/VCCA/vcca_full_wav/{file_num}.wav"

SILERO_MODEL, SILERO_UTILS = torch.hub.load(
    repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True
)

DEFAULT_THRESHOLD = 0.25  # Lower for more sensitivity, higher for less sensitivity
MAX_VALUE = 32768.0


def get_speech_timestamps(
    model: torch.nn.Module,
    utils: tuple,
    filepath: str,
    sample_rate: int = 16000,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict[str, float]]:
    audio_bytes = read_wav_file_to_bytes(filepath)
    """
    Uses Silero VAD to detect voiced segments in the audio bytes.
    """
    (get_speech_ts, _, _, _, _) = utils

    # Convert the byte stream into an array of floats
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / MAX_VALUE

    # The model expects a float32 tensor
    audio_tensor = torch.tensor(audio_np).unsqueeze(0)

    # Get timestamps where voice is detected
    speech_timestamps = get_speech_ts(
        audio_tensor, model, sampling_rate=sample_rate, threshold=threshold
    )

    # Update samples to timestamps
    for item in speech_timestamps:
        item["start"] = item["start"] / float(sample_rate)
        item["end"] = item["end"] / float(sample_rate)

    print(speech_timestamps)
    return speech_timestamps


def read_wav_file_to_bytes(file_path):
    with open(file_path, "rb") as wav_file:
        audio_bytes = wav_file.read()
    return audio_bytes


# gets timestamps and other information about how long it took and
# returns a pandas dataframe with lots of info
def extract_vad_features(
    SILERO_MODEL, SILERO_UTILS, filename, filepath
) -> pd.DataFrame:

    vad_features = {}

    vad_features["filepath"] = filepath
    vad_features["filename"] = filename

    start = time.time()
    timestamps = get_speech_timestamps(SILERO_MODEL, SILERO_UTILS, filepath)
    end = time.time()
    vad_features["timestamps"] = timestamps
    # silero_runtime = round((end - start) / 60, 2)
    silero_runtime = round((end - start), 2)
    vad_features["silero_runtime_seconds"] = silero_runtime

    ts = sorted(timestamps, key=lambda t: t["start"])
    gaps = [ts[i]["start"] - ts[i - 1]["end"] for i in range(1, len(ts))]
    number_of_silences = len(gaps)
    total_silence_time = sum(gaps)
    average_silence_length = (
        total_silence_time / number_of_silences
        if number_of_silences > 0
        else float("nan")
    )
    if timestamps[0]["start"] != 0:
        number_of_silences += 1
    vad_features["number_of_silences"] = number_of_silences
    vad_features["average_silence_length"] = round(average_silence_length, 3)

    """
    # if the first timestamp doesn't start at 0, add one
    # doesn't account for trailing gap at end since don't have duration here
    number_of_gaps = len(timestamps) - 1
    if timestamps[0].start != 0:
        number_of_gaps += 1
    vad_features[number_of_gaps] = number_of_gaps

    # for each timestamp, check in between the end and the start of the next one
    # add them all up
    # then divide by the number of gaps
    """

    columns = [
        "filepath",
        "filename",
        "silero_runtime_seconds",
        "timestamps",
        "number_of_silences",
        "average_silence_length",
    ]
    results = pd.DataFrame([vad_features], columns=columns)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=str, default=None)
    parser.add_argument("--filename", type=str, default=None)
    parser.add_argument("--outputfile", type=str, default=None)
    args = parser.parse_args()
    filename = args.filename
    directory = args.directory
    filepath = f"{directory}{filename}.wav"
    print("filepath in silero-vad: ", filepath)

    outputfile = args.outputfile

    if outputfile:
        results = extract_vad_features(SILERO_MODEL, SILERO_UTILS, filename, filepath)
        results.to_csv(
            f"data/vad/output/{outputfile}", mode="a", header=False, index=False
        )
    else:
        timestamps = get_speech_timestamps(
            SILERO_MODEL, SILERO_UTILS, filename, filepath
        )
        print(timestamps)
