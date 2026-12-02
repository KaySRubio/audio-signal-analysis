"""
VAD Experiment 4: Lower volume during silences longer than 1s (with padding)
1.	Modify the silero-vad timestamps to only include periods of non-speech that are longer than 1 second. Add 50ms of padding around periods of non-speech to avoid abrupt ends.
2.	Apply a gradual volume decrease of -20 db to the periods of non-speech longer than 1s, and gradually increase volume back to full before speech starts again.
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
5. Put empty csv output file in assets/csv/wer_output_volume_lowered.csv
6. Make sure these folders for audio exist, and VCCA files are available in them:
    assets/audio/VCCA/
    assets/audio/VCCA/silences_longer_than_1s_volume_lowered/
    assets/audio/lta/
    assets/audio/lta/silences_longer_than_1s_volume_lowered/
7. Run on a single file using these commands in terminal, OR use vad_processing_many_files.py for many files
    VCCA file
        python examples/nemo_engine/vad_processing_lower_volume_during_silences.py --filename 171167544 --manualtranscription 'has a new bag for school it is blue it has pictures of cats on it jill puts pencils in her bag she will write a story about her day then she puts crayons in her bag jill will draw a picture of her family jill puts a book in her bag it is about birds she will write read her book jill loves to read she puts her toy dog her bag his name is sam he is soft and brown jill smiles /i/ is happy to take sam to school her friends like sam they will play with him jill gets her bag at the end of the day she puts all her things' --modified_silero_timestamps '[{"start": 0.0, "end": 11.632}, {"start": 12.592, "end": 49.936}, {"start": 53.52, "end": 59.762}]'
    LTA file
        python examples/nemo_engine/vad_processing_modified_timestamps.py --filename 0b8238c7-481d-49bf-a352-029ee211ef1c_full --lta True --manualtranscription 'young pandas spend a lot of time playing /p_a1_n_d_eI1/ [silence] cubs /k/ [pau] /l_aI1_m/ climb trees they roll around and around and around they tumble down and get back up only they only to fall down again pandas cubs love to play but there are ways play [silence] ways play to so good for them too first play is /h_E1_l_T_@`0/ for cubs as panda cubs climb trees and roll around they get /S_t_rQ1_N_g/ stronger one day [sneeze] cubs [silence] /w_I1/ [sneeze] /w_I1/ will grow up and be on their own grow panda [silence] /g_roU1/ [pau] /n/ grown pandas need a [silence] need to be strong in the /w_aU1_t/ [undefined] other /ri1_z_@0_n_t_s/ play is [inhale] so good for cubs is that it teaches them about the world when panda cubs are exploring new places they learn more about the plants trees and animals around /D_@0/ them cubs learn that when' --modified_silero_timestamps '[{'start': 0.0, 'end': 9.936}, {'start': 11.024, 'end': 86.48}, {'start': 87.504, 'end': 100.88}, {'start': 102.608, 'end': 121.2}]'
8. See output in assets/csv/wer_output_volume_lowered.csv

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
import jiwer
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


def modify_timestamps_remove_short_silences_and_add_padding(
    timestamps: list[dict[str, float]],
    min_silence_sec: float = 1.0,
    padding_sec: float = 0.05,
) -> list[dict[str, float]]:
    if not timestamps:
        return []

    ts = sorted(timestamps, key=lambda t: t["start"])

    # Step 1: merge timestamps separated by a silence shorter than min_silence_sec
    merged = [dict(ts[0])]
    for seg in ts[1:]:
        gap = seg["start"] - merged[-1]["end"]
        if gap < min_silence_sec:
            merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
        else:
            merged.append(dict(seg))

    # Step 2: pad both sides of each remaining (removable) silence
    for i in range(1, len(merged)):
        merged[i - 1]["end"] += padding_sec
        merged[i]["start"] -= padding_sec

    # Step 3: handle leading silence before the first timestamp
    if merged[0]["start"] < min_silence_sec:
        merged[0]["start"] = 0.0
    else:
        merged[0]["start"] -= padding_sec

    return merged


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


# Function to split file into only timestamped sections and return array of audio.
# Assumes timestamps are in format {'start': time in seconds, 'end': time in seconds}
def split_audio_by_timestamps(
    audio: np.ndarray, timestamps: list[Timestamp], sr: int | float = 16000
) -> [np.ndarray]:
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
    return segments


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


def dip_volume(y, sr, start_s, end_s, gain_db=-20.0, ramp_s=0.08, start_low=False):
    """Dip between start_s and end_s with raised-cosine ramps.
    If start_low=True, the audio begins low at sample 0 and ramps up, finishing at end_s."""
    low = 10 ** (gain_db / 20)
    env = np.ones(len(y), dtype=np.float32)

    i0 = int(start_s * sr)
    i1 = min(int(end_s * sr), len(y))
    n_ramp = min(int(ramp_s * sr), (i1 - i0) // 2 if not start_low else i1)
    if n_ramp < 1:
        return y

    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_ramp, dtype=np.float32))  # 0 -> 1

    if start_low:
        env[: i1 - n_ramp] = low
    else:
        env[i0 : i0 + n_ramp] = 1 - (1 - low) * ramp  # down
        env[i0 + n_ramp : i1 - n_ramp] = low  # hold
    env[i1 - n_ramp : i1] = low + (1 - low) * ramp  # up

    return y * (env if y.ndim == 1 else env[:, None])


def dip_all_silences(
    y, sr, timestamps, gain_db=-20.0, ramp_s=0.08, lead_ramp_s=0.5, min_gap_s=0.0
):
    ts = sorted(timestamps, key=lambda t: t["start"])

    # Leading silence: start low, rise to full volume at the first speech start
    if ts and ts[0]["start"] > 0.0:
        y = dip_volume(
            y,
            sr,
            0.0,
            ts[0]["start"],
            gain_db,
            ramp_s=min(lead_ramp_s, ts[0]["start"]),
            start_low=True,
        )

    # Gaps between consecutive speech segments
    for prev, nxt in zip(ts, ts[1:]):
        if nxt["start"] - prev["end"] > min_gap_s:
            y = dip_volume(y, sr, prev["end"], nxt["start"], gain_db, ramp_s)

    return y


if __name__ == "__main__":
    model_path = (
        "assets/nemo/models/en_parakeet_hybrid_110m_phoneme_lit-tasks-alpha-sslm.tar.gz"
    )

    # parse all arguments from command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", type=str)
    parser.add_argument("--manualtranscription", type=str)
    parser.add_argument("--modified_silero_timestamps", type=str)
    parser.add_argument("--lta", type=bool, default=False)

    args = parser.parse_args()
    filename = args.filename
    manual_transcription = args.manualtranscription
    silero_timestamps_str = args.modified_silero_timestamps
    timestamps = json.loads(silero_timestamps_str)
    lta = args.lta

    if lta:
        print("processing: ", filename, ".opus")
        file_types = ["full", "clipped"]
        download_audio_files_by_id(
            [filename], S3_BUCKET, S3_PREFIX, file_types, "assets/audio/lta"
        )
        filepath = f"assets/audio/lta/{filename}.opus"
        audio_bytes = opus_file_to_wav_bytes(filepath)
        audio, sr = read_opus_file(filepath)
        filepath_volume_lowered = (
            f"assets/audio/lta/silences_longer_than_1s_volume_lowered/{filename}.wav"
        )
    else:
        print("processing: ", filename, ".wav")
        filepath = f"assets/audio/VCCA/{filename}.wav"
        with open(filepath, "rb") as f:
            audio_bytes = f.read()
        audio, sr = read_wav_file(filepath)
        filepath_volume_lowered = (
            f"assets/audio/VCCA/silences_longer_than_1s_volume_lowered/{filename}.wav"
        )

    print("Loading NeMo engine (this takes a minute)...")
    engine = Engine(model_path)  # TODO - move to outer file?
    print("NeMo engine loaded")

    result = engine.run_recognition(
        BytesIO(audio_bytes),
        enable_phonemes=True,
        extract_pitch=False,
        extract_energy=False,
    )

    wer_transform = jiwer.Compose(
        [
            jiwer.RemoveKaldiNonWords(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemoveWhiteSpace(replace_by_space=True),
            jiwer.RemoveEmptyStrings(),
            jiwer.ReduceToListOfListOfWords(word_delimiter=" "),
        ]
    )

    audio = dip_all_silences(audio, sr, timestamps)
    sf.write(filepath_volume_lowered, audio, sr)

    with open(filepath_volume_lowered, "rb") as f:
        audio_bytes_volume_lowered_during_silences = f.read()

    result_silences_removed = engine.run_recognition(
        BytesIO(audio_bytes_volume_lowered_during_silences),
        enable_phonemes=True,
        extract_pitch=False,
        extract_energy=False,
    )

    nemo_transcription_volume_lowered_during_silences = result_silences_removed.results[
        0
    ].transcription
    print("Transcription: ", nemo_transcription_volume_lowered_during_silences)

    # WER
    nemo_wer_volume_lowered_during_silences = round(
        jiwer.wer(
            manual_transcription,
            nemo_transcription_volume_lowered_during_silences,
            reference_transform=wer_transform,
            hypothesis_transform=wer_transform,
        ),
        3,
    )

    print("WER_silences_removed: ", nemo_wer_volume_lowered_during_silences)

    # Set up data structure that will eventually be output
    results = {}
    results["filename"] = filename

    results["nemo_transcription_volume_lowered_during_silences"] = (
        nemo_transcription_volume_lowered_during_silences
    )
    results["nemo_wer_volume_lowered_during_silences"] = (
        nemo_wer_volume_lowered_during_silences
    )

    columns = [
        "filename",
        "nemo_transcription_volume_lowered_during_silences",
        "nemo_wer_volume_lowered_during_silences",
    ]
    results_pd = pd.DataFrame([results], columns=columns)

    results_pd.to_csv(
        "assets/csv/wer_output_volume_lowered.csv",
        mode="a",
        header=False,
        index=False,
    )
