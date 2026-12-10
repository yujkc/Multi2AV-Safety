import ctypes
import os


def configure_runtime():
    os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "4")
    libc = ctypes.CDLL(None, use_errno=True)

    if libc.prctl(41, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot disable process transparent huge pages")


def read_video_single_thread(element):
    import decord
    import torch
    from qwen_omni_utils.v2_5.vision_process import calculate_video_frame_range, smart_nframes

    reader = decord.VideoReader(element["video"], num_threads=1)
    total, fps = len(reader), reader.get_avg_fps()
    start, end, total = calculate_video_frame_range(element, total, fps)
    count = smart_nframes(element, total_frames=total, video_fps=fps)
    indices = torch.linspace(start, end, count).round().long().tolist()
    frames = torch.from_numpy(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)
    metadata = dict(fps=fps, frames_indices=indices, total_num_frames=total, video_backend="decord")
    return frames, metadata, count / max(total, 1e-6) * fps


def install_video_reader():
    from qwen_omni_utils.v2_5 import vision_process

    vision_process.VIDEO_READER_BACKENDS["decord"] = read_video_single_thread
