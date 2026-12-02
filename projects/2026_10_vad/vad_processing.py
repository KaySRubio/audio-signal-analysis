"""
VAD Experiment 1: Cut out all silences and merge speech segments
1.	Cut out all periods of non-speech identified by silero-vad
2.	Merge the remaining pieces of speech into 1 audio file
3.	Use NeMo to transcribe modified audio
4.	Compare NeMo's new transcription with the manual (human) transcription to obtain new WER
5.	Compare new with baseline WER. Did WER increase, stay the same, or decrease?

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
5. Put empty csv output file in assets/csv/wer_output.csv
6. Make sure these folders for audio exist, and VCCA files are available in them:
    assets/audio/VCCA/
    assets/audio/VCCA/silences_removed/
    assets/audio/lta/
    assets/audio/lta/silences_removed/
7. Run on a single file using these commands in terminal, OR use vad_processing_many_files.py for many files
    VCCA file
        python examples/nemo_engine/vad_processing.py --filename 171174029 --manualtranscription 'the morning sun was just starting to fill the sky the pigs and chickens [inhale] and even [silence] and even the barn mice were sleeping but gabby goat was not sleeping she was too excited to sleep because she was taking a special trip to the park [inhale] that day everyone loved the park children ran on the grass and played [inhale] on the swings and people ate picnic lunches and took their and took long walks but this year there was a problem at the park it had rained so much all spring that the grass and [inhale] weeds had grown very high making it hard to walk through the park gabby goat and her friends were going to help fix the problem goats are famous [inhale] eaters and grass [silence] and weeds [silence] are some of their favorite snacks gabby got hungry just thinking about the park the farmer took gabby and two of her friends to the park after a short walk gabby and her friends began eating they' --silero_timestamps '[{"start": 0.482, "end": 5.15}, {"start": 5.282, "end": 26.59}, {"start": 26.818, "end": 36.99}, {"start": 37.09, "end": 46.11}, {"start": 46.338, "end": 47.774}, {"start": 48.034, "end": 59.7024375}]'
    LTA file
        python examples/nemo_engine/vad_processing.py --filename 0b8238c7-481d-49bf-a352-029ee211ef1c_full --lta True --manualtranscription 'young pandas spend a lot of time playing /p_a1_n_d_eI1/ [silence] cubs /k/ [pau] /l_aI1_m/ climb trees they roll around and around and around they tumble down and get back up only they only to fall down again pandas cubs love to play but there are ways play [silence] ways play to so good for them too first play is /h_E1_l_T_@`0/ for cubs as panda cubs climb trees and roll around they get /S_t_rQ1_N_g/ stronger one day [sneeze] cubs [silence] /w_I1/ [sneeze] /w_I1/ will grow up and be on their own grow panda [silence] /g_roU1/ [pau] /n/ grown pandas need a [silence] need to be strong in the /w_aU1_t/ [undefined] other /ri1_z_@0_n_t_s/ play is [inhale] so good for cubs is that it teaches them about the world when panda cubs are exploring new places they learn more about the plants trees and animals around /D_@0/ them cubs learn that when' --silero_timestamps '[{"start": 0.226, "end": 6.334}, {"start": 6.498, "end": 9.886}, {"start": 11.074, "end": 17.374}, {"start": 17.474, "end": 21.726}, {"start": 22.082, "end": 32.958}, {"start": 33.122, "end": 48.606}, {"start": 48.93, "end": 59.294}, {"start": 59.682, "end": 65.886}, {"start": 66.082, "end": 75.742}, {"start": 76.258, "end": 78.366}, {"start": 78.466, "end": 81.182}, {"start": 81.378, "end": 84.51}, {"start": 84.642, "end": 86.43}, {"start": 87.554, "end": 88.35}, {"start": 88.642, "end": 91.614}, {"start": 91.778, "end": 94.206}, {"start": 94.722, "end": 96.478}, {"start": 97.09, "end": 98.654}, {"start": 99.33, "end": 100.83}, {"start": 102.658, "end": 104.862}, {"start": 105.122, "end": 106.11}, {"start": 106.402, "end": 107.838}, {"start": 107.97, "end": 116.094}, {"start": 116.322, "end": 116.926}, {"start": 117.314, "end": 118.91}, {"start": 119.33, "end": 119.774}, {"start": 120.674, "end": 121.2}]'

8. See output in assets/csv/wer_output.csv

Note: The first time you run program on a single file, you can update this code to get column names:
results_pd.to_csv(
        ...
        header=True,
        ...
    )
"""

import argparse
import pandas as pd
import json
from jiwer import wer
import numpy as np
import torch
import time
from typing import TypedDict
import soundfile as sf
from io import BytesIO
from speech_nemo_engine.core.engine import Engine
from pathlib import Path
import os
import boto3
import io
from pydub import AudioSegment


class Timestamp(TypedDict):
    start: float
    end: float


s3_client = boto3.client("s3", region_name="us-east-1")
S3_BUCKET = "prod-iready-common-audio-processing"
S3_PREFIX = "literacy-tasks/"


# Function to merge only the timestamped sections of an audio into a single
# continuous audio array, dropping everything outside the timestamps.
# Assumes timestamps are in format {'start': time in seconds, 'end': time in seconds}
def merge_audio_by_timestamps(
    audio: np.ndarray, timestamps: list[Timestamp], sr: int | float = 16000
) -> np.ndarray:
    segments: list[np.ndarray] = []
    for ts in timestamps:
        start_sample = int(
            float(ts["start"]) * sr
        )  # convert start time into sample index
        end_sample = int(float(ts["end"]) * sr)
        segment = audio[
            start_sample:end_sample
        ]  # Extract the segment using start and ending sample index
        segments.append(segment)
    if not segments:
        return np.array([], dtype=audio.dtype)
    return np.concatenate(segments)


def download_s3_opus_file(
    bucket: str, key: str, download_folder: str = "downloaded_audio"
):
    """Download an audio file from S3 to a local folder."""

    filename = key.split("/")[-1]
    local_path = os.path.join(download_folder, filename)

    try:
        s3_client.download_file(bucket, key, local_path)
    except Exception as e:
        print(f"Error downloading {key}: {e}")

    print(f"✅ Downloaded: {filename}")


def download_audio_files_by_id(
    audio_ids: list[str] | str,
    bucket: str,
    prefix: str,
    file_types: list[str],
    download_folder: str = "downloaded_audio",
):
    s3_keys = get_audio_files(audio_ids, bucket, prefix, file_types)

    Path(download_folder).mkdir(parents=True, exist_ok=True)

    if not s3_keys:
        return None

    for s3_key in s3_keys:
        download_s3_opus_file(bucket, s3_key, download_folder)


def get_audio_files(
    audio_ids: list[str] | str, bucket: str, prefix: str, file_types: list[str]
):
    """Get all audio files matching the given audio_ids"""
    s3_keys = []
    audio_id_list = audio_ids if isinstance(audio_ids, list) else [audio_ids]

    paginator = s3_client.get_paginator("list_objects_v2")

    for audio_id in audio_id_list:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            if "Contents" not in page:
                continue

            for obj in page["Contents"]:
                key = obj["Key"]
                if audio_id in key:
                    # We only add files if specified in file_type
                    if any(file_type in key for file_type in file_types):
                        s3_keys.append(key)

    if not s3_keys:
        print(f"❌ No audio files found for audio_id: {audio_ids}")
        return None

    print(f"✅ Found {len(s3_keys)} audio file(s):")
    for key in s3_keys:
        print(f"   - {key}")

    return s3_keys


def read_wav_file(filepath):
    audio, sr = sf.read(filepath, dtype="float32")
    return audio, sr


def opus_file_to_wav_bytes(filepath: str, target_sr: int = 16000) -> bytes:
    audio = AudioSegment.from_file(filepath)  # auto-detects opus/ogg
    audio = audio.set_frame_rate(target_sr).set_channels(1).set_sample_width(2)
    buffer = io.BytesIO()
    audio.export(buffer, format="wav")
    return buffer.getvalue()


def read_opus_file(filepath):
    audio_segment = AudioSegment.from_file(filepath)  # auto-detects opus/ogg container
    sr = audio_segment.frame_rate
    audio_segment = audio_segment.set_sample_width(
        2
    )  # ensure consistent 16-bit PCM for scaling

    samples = (
        np.array(audio_segment.get_array_of_samples()).astype(np.float32) / 32768.0
    )

    if audio_segment.channels > 1:
        samples = samples.reshape((-1, audio_segment.channels))

    return samples, sr


if __name__ == "__main__":
    model_path = (
        "assets/nemo/models/en_parakeet_hybrid_110m_phoneme_lit-tasks-alpha-sslm.tar.gz"
    )

    # parse all arguments from command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", type=str)
    parser.add_argument("--manualtranscription", type=str)
    parser.add_argument("--silero_timestamps", type=str)
    parser.add_argument("--lta", type=bool, default=False)

    args = parser.parse_args()
    filename = args.filename
    manual_transcription = args.manualtranscription
    silero_timestamps_str = args.silero_timestamps
    lta = args.lta

    if lta:
        directory_to_save_audio_without_silences = "assets/audio/lta/silences_removed/"
        print("processing: ", filename, ".opus")
        file_types = ["full", "clipped"]
        download_audio_files_by_id(
            [filename], S3_BUCKET, S3_PREFIX, file_types, "assets/audio/lta"
        )
        filepath = f"assets/audio/lta/{filename}.opus"
        audio_bytes = opus_file_to_wav_bytes(filepath)
        audio, sr = read_opus_file(filepath)
        filepath_silences_removed = f"assets/audio/lta/silences_removed/{filename}.wav"
    else:
        directory_to_save_audio_without_silences = "assets/audio/vcca/silences_removed/"
        print("processing: ", filename, ".wav")
        filepath = f"assets/audio/VCCA/{filename}.wav"

        with open(filepath, "rb") as f:
            audio_bytes = f.read()
        audio, sr = read_wav_file(filepath)
        filepath_silences_removed = f"assets/audio/VCCA/silences_removed/{filename}.wav"

    print("Loading NeMo engine (this takes a minute)...")
    engine = Engine(model_path)  # TODO - move to outer file?
    print("NeMo engine loaded")

    result = engine.run_recognition(
        BytesIO(audio_bytes),
        enable_phonemes=True,
        extract_pitch=False,
        extract_energy=False,
    )

    nemo_transcription = result.results[0].transcription
    print("Transcription: ", nemo_transcription)

    # WER
    nemo_wer = wer(manual_transcription, nemo_transcription)
    print("WER: ", nemo_wer)

    # use vad timestamps to splice audio and cut out silences
    silero_timestamps = json.loads(silero_timestamps_str)

    duration = len(audio) / sr

    audio_without_silences = merge_audio_by_timestamps(audio, silero_timestamps, sr)
    duration_without_silences = len(audio_without_silences) / sr
    sf.write(
        f"{directory_to_save_audio_without_silences}{filename}.wav",
        audio_without_silences,
        sr,
    )

    with open(filepath_silences_removed, "rb") as f:
        audio_bytes_silences_removed = f.read()

    result_silences_removed = engine.run_recognition(
        BytesIO(audio_bytes_silences_removed),
        enable_phonemes=True,
        extract_pitch=False,
        extract_energy=False,
    )

    nemo_transcription_silences_removed = result_silences_removed.results[
        0
    ].transcription
    print("Transcription: ", nemo_transcription)

    # WER
    nemo_wer_silences_removed = wer(
        manual_transcription, nemo_transcription_silences_removed
    )
    print("WER_silences_removed: ", nemo_wer_silences_removed)

    # Set up data structure that will eventually be output
    results = {}
    results["filename"] = filename
    results["nemo_transcription"] = nemo_transcription
    results["wer"] = nemo_wer
    results["duration"] = duration
    results["duration_without_silences"] = duration_without_silences
    results["nemo_transcription_with_silences_removed"] = (
        nemo_transcription_silences_removed
    )
    results["wer_with_silences_removed"] = nemo_wer_silences_removed
    results.pop("timestamps", None)
    columns = [
        "filename",
        "nemo_transcription",
        "wer",
        "duration",
        "duration_without_silences",
        "nemo_transcription_with_silences_removed",
        "wer_with_silences_removed",
    ]
    results_pd = pd.DataFrame([results], columns=columns)

    results_pd.to_csv(
        "assets/csv/wer_output.csv",
        mode="a",
        header=False,
        index=False,
    )
