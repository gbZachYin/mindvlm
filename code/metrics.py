import torch

METRIC_NAMES = ['bleu@1', 'bleu@2', 'bleu@3', 'bleu@4', 'rouge', 'meteor', 'cider', 'spice']


# --------------------------------------------------------
# Neural-visual alignment (training logs)
# --------------------------------------------------------
def clip_accuracy(similarity: torch.Tensor) -> dict:
    """Number of correct in-batch retrievals: fMRI -> image ('fmri') and image -> fMRI ('image')."""
    n_samples = similarity.size(0)
    gt = torch.arange(n_samples).to(similarity.device)
    return {
        'n_samples': n_samples,
        'fmri': (similarity.argmax(-1) == gt).sum().item(),
        'image': (similarity.argmax(0) == gt).sum().item(),
    }


# --------------------------------------------------------
# Captioning metrics (pycocoevalcap; METEOR, SPICE and the PTB tokenizer need Java)
# --------------------------------------------------------
def coco_tokenize(refs, cands):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    tokenizer = PTBTokenizer()
    refs = {idx: [{"caption": r} for r in c_refs] for idx, c_refs in enumerate(refs)}
    cands = {idx: [{"caption": c}] for idx, c in enumerate(cands)}
    return tokenizer.tokenize(refs), tokenizer.tokenize(cands)


def caption_metrics(preds, refs, spice=True):
    """Corpus-level BLEU@1-4, ROUGE-L, METEOR, CIDEr and SPICE.

    preds: list of N generated captions; refs: list of N lists of reference captions.
    Returns a dict of floats in [0, 1] (the paper reports them x100).
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge

    assert len(preds) == len(refs)
    refs_tok, cands_tok = coco_tokenize(refs, preds)

    out = {}
    bleu, _ = Bleu(4).compute_score(refs_tok, cands_tok)
    out.update({f'bleu@{n + 1}': float(b) for n, b in enumerate(bleu)})
    out['rouge'] = float(Rouge().compute_score(refs_tok, cands_tok)[0])
    out['meteor'] = float(Meteor().compute_score(refs_tok, cands_tok)[0])
    out['cider'] = float(Cider().compute_score(refs_tok, cands_tok)[0])
    if spice:
        from pycocoevalcap.spice.spice import Spice
        out['spice'] = float(Spice().compute_score(refs_tok, cands_tok)[0])
    return out


def format_metrics(metrics):
    return ' | '.join(f'{k} {100 * metrics[k]:.2f}' for k in METRIC_NAMES if k in metrics)
