import io
import torch
import torch.nn as nn

def copy_weights(src: nn.Module, dst: nn.Module) -> nn.Module:
    # TODO: serialize src's state dict into a buffer, rewind, then load it into dst

    # io settings (use mem here instead of disk)
    buf = io.BytesIO()

    # save the src dict to the buffer
    torch.save(src.state_dict(), buf)
    
    # move the ptr to the beginning
    buf.seek(0)
    
    # load to the dst module
    dst.load_state_dict(
        torch.load(buf, weights_only=True) # load it from the the buf
    )
    
    return dst

