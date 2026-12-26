"""Optional override of the epochs at which training hooks run.

EPOCHS=None keeps every historical schedule byte-for-byte. A caller that
selects training length on validation sets one shared schedule for all models.
"""
EPOCHS = None


def due(epoch, default):
    return epoch in (default if EPOCHS is None else EPOCHS)
