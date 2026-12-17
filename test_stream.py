# Training must compute what runs live: each clip in a padded training batch gets the probability
# that inference.py's Predictor reaches streaming the same clip frame by frame.
# Run from the project root: python test_stream.py
import torch
from torch.nn.utils.rnn import pad_sequence

import inference as I
import train as T

torch.manual_seed(0)
model = T.TransformerXLClassifier().eval()
live = I.TransformerXLClassifier()
live.load_state_dict(model.state_dict())

lengths = [1, 5, 41, 130]  # inside the 40-frame memory, and rolling it more than twice
clips = [torch.randn(n, T.INPUT_DIM) for n in lengths]
x = pad_sequence(clips, batch_first=True)
pad_mask = torch.arange(x.size(1)) >= torch.tensor(lengths).unsqueeze(1)
with torch.no_grad():
    logits, _ = model(x, pad_mask=pad_mask, memories=model.init_memory(len(clips), "cpu"))

for clip, p in zip(clips, torch.sigmoid(logits).tolist()):
    predictor = I.Predictor(live, torch.device("cpu"), mem_len=T.MEM_LEN)
    for frame in clip:
        _, q = predictor.update(frame.unsqueeze(0))
    assert abs(p - q) < 1e-5, f"clip of {len(clip)} frames: training {p:.6f}, live {q:.6f}"

print("stream checks passed")
