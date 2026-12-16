import torch
from torch.utils.data import DataLoader


class BaseDataLoader():
    """Shared wrapper around a torch ``DataLoader`` for the datasets that draw
    batches from a ``torch.utils.data.Dataset`` (NDX100, EEG, Power, QMUL).

    Subclasses only implement :meth:`make_dataset`, which returns a fresh
    ``Dataset``. The loader is re-created on ``StopIteration`` so sampling can
    continue indefinitely across epochs.

    If ``config.data_seed`` is set, a dedicated ``torch.Generator`` seeds the
    shuffle, decoupling batch order from the model-initialisation seed; when it
    is ``None`` the global RNG is used, reproducing the original behaviour.
    """
    BATCH_SIZE = 1

    def __init__(self, config):
        self.config = config
        _ds = getattr(config, "data_seed", None)
        self._gen = torch.Generator().manual_seed(int(_ds)) if _ds is not None else None
        self.data_loader = iter(self._new_loader())

    def make_dataset(self):
        """Return a fresh ``torch.utils.data.Dataset`` for ``self.config``."""
        raise NotImplementedError

    def _new_loader(self):
        return DataLoader(dataset    = self.make_dataset(),
                          batch_size = self.BATCH_SIZE,
                          shuffle    = True,
                          generator  = self._gen)

    def sample_data(self):
        """Sample one batch, squeezing the singleton batch dimension."""
        try:
            inputs, labels = next(self.data_loader)
        except StopIteration:
            self.data_loader = iter(self._new_loader())
            inputs, labels = next(self.data_loader)
        return inputs.squeeze(0), labels.squeeze(0)
