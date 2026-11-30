import threading
from typing import Optional, Tuple

_lock = threading.Lock()
_request_counter = 0

def get_next_key_pair(num_keys: int, need_brain: bool = True) -> Tuple[Optional[int], int]:
    global _request_counter
    if num_keys <= 0:
        return (None, 0) if not need_brain else (0, 0)

    with _lock:
        req_idx = _request_counter
        _request_counter = (_request_counter + 1) % max(1, num_keys)

    if not need_brain:
        return (None, req_idx % num_keys)

    if num_keys == 1:
        return (0, 0)

    brain_idx = req_idx % num_keys
    chat_idx = (req_idx + 1) % num_keys
    return (brain_idx, chat_idx)
