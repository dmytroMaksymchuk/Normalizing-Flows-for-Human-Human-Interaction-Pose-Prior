from pathlib import Path

class FastSample:
    def __init__(self, frame_id: str):
        self.frame_id = frame_id


class FastHi4DSequence:
    def __init__(
        self,
        seq_dir: str | Path,
        include_patterns: tuple = ("smplx*.npz",),
        exclude_patterns: tuple = (),
    ):
        self.seq_dir = Path(seq_dir)

        files = []
        for pat in include_patterns:
            files.extend(self.seq_dir.rglob(pat))

        if exclude_patterns:
            excluded = set()
            for pat in exclude_patterns:
                excluded.update(self.seq_dir.rglob(pat))
            files = [f for f in files if f not in excluded]

        self.files = sorted(set(files))

        # Expect seq_dir = .../pairXX/seqYY
        self.pair_name = self.seq_dir.parent.parent.name
        self.seq_name = self.seq_dir.parent.name

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        frame_num = self.files[idx].stem[:6]
        return FastSample(f"{self.pair_name}/{self.seq_name}/{frame_num}")