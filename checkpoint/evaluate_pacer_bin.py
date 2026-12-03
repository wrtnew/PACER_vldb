import argparse
import copy
import struct
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset



DATASETS = {
    (6, 9, 128): "har", (3, 1, 5120): "fault_a", (5, 113, 100): "Opportunity",
    (5, 1, 3000): "sleep", (7, 1, 96): "electric", (10, 1, 600): "insect",
    (4, 1, 128): "TwoPatterns", (9, 10, 23): "Tiselac",
    (82, 1, 24): "Pedestrian", (17, 10, 24): "S2Agri-10pc-17",
}


RELEASE_NAMES = {'har': 'HAR', 'fault_a': 'Fault', 'sleep': 'Sleep', 'electric': 'Electric', 'insect': 'Insect', 'TwoPatterns': 'TP'}


def decode(blob):
    if len(blob) < 128:
        raise ValueError("Truncated PACER header")
    magic, version, kind, codec, y, n, c, length, stored, degree, g, words = struct.unpack_from("<8s11I", blob)
    if (magic, version, kind, codec, stored) != (b"HARSUPP1", 1, 2, 0, length):
        raise ValueError("Expected an uncompressed PACER rFFT artifact")
    dataset = DATASETS.get((y, c, length))
    if dataset is None:
        raise ValueError(f"Unknown dataset dimensions {(y, c, length)}")
    per_instance = y * c * (degree + 1) + 2 * g
    budgets = [1, 5] if dataset in ("har", "fault_a", "Opportunity") else [1, 5, 10]
    matches = [b for b in budgets if (b*y*c*length - g)//per_instance == n]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely identify BPC for {dataset}: {matches}")
    bpc = matches[0]
    if words != n * per_instance + g or len(blob) != 128 + 4 * words:
        raise ValueError("PACER payload length mismatch")
    poly_words = y * n * c * (degree + 1)
    values = np.frombuffer(blob, "<f4", poly_words + 2*n*g, offset=128)
    poly = values[:poly_words].reshape(y, n, c, degree + 1)
    real, imag = values[poly_words:].reshape(2, n, g)
    slots = np.frombuffer(blob, "<u4", g, offset=128 + 4*(words-g))
    bins = length//2 + 1
    if np.unique(slots).size != g or np.any(slots >= y*c*bins):
        raise ValueError("Invalid PACER frequency indices")
    cls, channel, freq = np.unravel_index(slots, (y, c, bins))
    spectrum = np.zeros((y,n,c,bins), np.complex64)
    spectrum[cls, :, channel, freq] = (real + 1j*imag).T
    basis = np.polynomial.legendre.legvander(np.linspace(-1,1,length), degree)
    x = np.einsum("yncd,ld->yncl", poly, basis) + np.fft.irfft(spectrum, n=length, norm="ortho")
    x = x.reshape(y*n,c,length).astype(np.float32)
    return x, np.repeat(np.arange(y),n), dataset, bpc, (y,c,length)


def cnnbn(classes, channels, length):
    torch.manual_seed(2025)
    layers = []
    for _ in range(3):
        layers.extend([nn.Conv1d(channels,32,3,padding=1), nn.BatchNorm1d(32),
                       nn.ReLU(inplace=True), nn.MaxPool1d(2)])
        channels = 32
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(32*(length//8),classes))


def arrays(folder, classes, channels, length):
    for cls in range(classes):
        a = np.load(folder / f"{cls:05d}.npy", mmap_mode="r", allow_pickle=False)
        if a.ndim == 2 and channels == 1:
            a = a[:, None, :]
        if a.shape[1:] != (channels, length):
            raise ValueError(f"Invalid reference data shape {a.shape} in {folder}")
        yield a


@lru_cache(maxsize=64)
def normalization(folder, shape):
    classes, channels, length = shape
    count = 0
    mean = np.zeros(channels)
    m2 = np.zeros(channels)
    for a in arrays(folder/"train", *shape):
        for start in range(0, len(a), 512):
            x = np.asarray(a[start:start+512], dtype=np.float64)
            size = len(x) * length
            batch_mean = x.mean(axis=(0, 2))
            batch_m2 = np.square(x-batch_mean[None,:,None]).sum(axis=(0, 2))
            delta = batch_mean-mean
            m2 += batch_m2 + delta**2 * (count*size/(count+size))
            mean += delta*(size/(count+size))
            count += size
    std = np.sqrt(m2/(count-1))
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError(f"Invalid normalization for {folder}")
    return tuple(torch.from_numpy(x.astype("float32")).view(1,-1,1) for x in (mean,std))


def real_split(folder, shape, stats):
    mean, std = stats
    inputs, labels = [], []
    for cls, a in enumerate(arrays(folder,*shape)):
        if len(a):
            x = torch.from_numpy(np.array(a,dtype=np.float32))
            inputs.append(x.sub_(mean).div_(std))
            labels.append(torch.full((len(a),), cls, dtype=torch.long))
    return TensorDataset(torch.cat(inputs),torch.cat(labels))


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for x,y in loader:
        correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
    return correct / len(loader.dataset)


def evaluate(path, root, device, seed):
    x,y,dataset,bpc,shape = decode(path.read_bytes())
    folder = root/dataset
    if not folder.is_dir():
        folder = root/RELEASE_NAMES.get(dataset, dataset)
    stats = normalization(folder,shape)
    is_agri = dataset == "S2Agri-10pc-17"
    epochs = 500 if is_agri else 200
    batch = 4096 if is_agri else 1024
    eval_batch = min(batch, max(32, 4194304//(32*shape[2])))
    validation = DataLoader(real_split(folder/"val",shape,stats),batch_size=eval_batch)
    training = DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y).long()),
                          batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
    net = cnnbn(*shape).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=1e-4)
    best = -1
    for epoch in range(epochs):
        net.train()
        for group in opt.param_groups:
            group["lr"] = .005 * (1 + math.cos(math.pi*epoch/epochs))/2
        for bx,by in training:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(bx.to(device)),by.to(device))
            loss.backward()
            opt.step()
        if epoch % 10 == 0 or epoch == epochs-1:
            score = accuracy(net,validation,device)
            if score > best:
                best = score
                state = copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    test = DataLoader(real_split(folder/"test",shape,stats),batch_size=eval_batch)
    result = accuracy(net,test,device)
    print(f"{dataset}  BPC={bpc}  test_accuracy={result*100:.3f}%  file={path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs",nargs="+",help="Explicit .bin paths or @list.txt")
    parser.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parent/"data")
    parser.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed",type=int,default=2026,help="Student minibatch shuffle seed")
    args = parser.parse_args()
    paths = []
    for item in args.inputs:
        if item.startswith("@"):
            manifest = Path(item[1:])
            paths.extend(manifest.parent/line.strip() for line in manifest.read_text(encoding="utf-8-sig").splitlines()
                         if line.strip() and not line.lstrip().startswith("#"))
        else:
            paths.append(Path(item))
    if not paths:
        parser.error("No input binaries")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    for path in paths:
        evaluate(path,args.data_root,args.device,args.seed)


if __name__ == "__main__":
    main()
