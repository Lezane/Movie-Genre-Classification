#!/usr/bin/env python3
"""Movie Genre Classification: sanity checks 2/3 for NVIDIA DGX Spark.

Place this file in the existing repository root. Reuses config.set_seed,
dataset.prepare_data, vlm.extract_embeddings, compare_qwen8b_clip's feature
wrapper/CLIP extractor, and resnet.MoviePosterDataset. No other file is changed.

CHECK 2: frozen Qwen3-VL-4B, Qwen3-VL-8B and CLIP with LR and MLP heads.
CHECK 3: frozen Qwen3-VL-4B with LR/MLP, plus end-to-end pretrained ResNet-18.
Both use train/validation/test = approximately 60/20/20 (integer rounding).
The original run_resnet used 80/20; this script deliberately fixes that split.
ResNet: ImageNet weights, 224x224, BCE, Adam lr=1e-4, batch=64, 10 epochs;
validation micro-F1 selects the epoch. LR and MLP retain the repository grids,
scaling, 0.5 threshold and validation micro-F1 selection. LR C=.1,.3,1,3;
MLP raw features, widths (128,), (256,), (128,64), max_iter=500.

Use a Spark-compatible CUDA PyTorch + torchvision installation (do not replace
it with generic CPU wheels). Install additional dependencies in that environment:
  python -m pip install 'transformers==4.57.1' accelerate qwen-vl-utils \
      pillow pandas scikit-learn tqdm requests kagglehub matplotlib tabulate
Default Qwen precision is BF16 (no bitsandbytes). To match the old Colab
quantization use --precision 4bit with a Spark-compatible bitsandbytes build.
BF16 reruns must not be interpreted as numerically identical to old 4-bit runs.

Examples (run from repository root):
  python sanity_checks_2_3.py --check 2 --original-csv movies.csv \
      --poster-dir posters --original-manifest qwen8b_clip_results/split_manifest.csv
  python sanity_checks_2_3.py --check 3 --download-kaggle --epochs 10
  python sanity_checks_2_3.py --check both --download-kaggle
  python sanity_checks_2_3.py --report outputs/<run>/check_2
  python sanity_checks_2_3.py --report outputs/<run>/check_3

EXACT CHECK-2 MEMBERSHIP: --original-manifest accepts the CSV from
compare_qwen8b_clip.py or the earlier sanity script; --original-classes can
supply its classes.json. Paths can be remapped using --poster-dir (basenames).
Without a manifest the repository's prepare_data(seed=50) is reused; identical
historical membership requires the same CSV and same available poster files.
No deduplication/filtering is applied to check 2. Invalid images stop the run
instead of silently changing its splits. Keep old manifests/posters together.

Check 3 downloads Kaggle metadata with --download-kaggle, or accepts
--kaggle-csv /path/MovieGenre.csv and optional --kaggle-image-dir. Supports
Genre plus Poster/Poster_Url, image_path, or local IMDb-ID image filenames.
Missing posters and duplicates are reported before the shared split is made.
It retrains heads on Kaggle; this is not cross-dataset zero-shot transfer.

Metrics: micro_f1, macro_f1, subset_accuracy (exact multilabel match).
Charts and terminal tables show micro-F1 and subset accuracy by default.
All scores are fractions in [0,1].

Each timestamped outputs/ run stores check_2/ and/or check_3/ with results.csv,
results.txt/md, results.png (bars), table.png, predictions, per-class scores,
split_manifest.csv, classes.json, cached feature shards and run configuration.
ResNet additionally saves history.csv and resnet_best.pt. Rebuild plots or
print tables over SSH using --report; no model downloads/GPU needed for this.
--resume /path/to/run resumes completed results/features and freezes data;
interrupted head fitting or ResNet training restarts that unfinished model.
--pilot-per-split N caps EACH of the five chunks: for smoke tests only.
"""
from __future__ import annotations
import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
import random
import re
import time
import platform
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, hamming_loss
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

MODELS = {'qwen4b': 'Qwen/Qwen3-VL-4B-Instruct',
          'qwen8b': 'Qwen/Qwen3-VL-8B-Instruct',
          'clip': 'openai/clip-vit-base-patch32'}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def genres(value):
    value = str(value).strip()
    if value.startswith('['):
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(f'Invalid genres: {value}')
    else:
        parsed = re.split(r'[,|]', value)
    return sorted({str(g).strip() for g in parsed if str(g).strip()})


def column(df, aliases, required=True):
    names = {re.sub(r'[^a-z0-9]', '', str(c).lower()): c for c in df.columns}
    for alias in aliases:
        if alias in names:
            return names[alias]
    if required:
        raise ValueError(f'Expected one of {aliases}; available columns: {list(df.columns)}')
    return None


def prepare(csv, image_dir, out, seed, max_samples, workers):
    import requests
    try:
        df = pd.read_csv(csv, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(csv, encoding='latin-1')
    genre_col = column(df, ['genre', 'genres'])
    local_col = column(df, ['imagepath', 'posterpath'], False)
    url_col = column(df, ['posterurl', 'poster', 'posterlink'], False)
    id_col = column(df, ['imdbid', 'movieid', 'id'], False)
    if not local_col and not url_col and not (image_dir and id_col):
        raise ValueError('Need image_path, poster URL, or image directory plus IMDb ID.')
    cache = out / 'posters'
    cache.mkdir(parents=True, exist_ok=True)
    image_index = {}
    if image_dir:
        for p in sorted(Path(image_dir).rglob('*')):
            if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
                for key in [p.stem, p.stem.removeprefix('tt').lstrip('0')]:
                    if key in image_index and image_index[key] != p:
                        raise ValueError(f'Ambiguous image ID {key}: {image_index[key]} / {p}')
                    image_index[key] = p.resolve()
    records = df.to_dict('records')
    # Pilot sampling before downloading avoids fetching the entire dataset.
    if max_samples and len(records) > max_samples:
        indices = np.random.default_rng(seed).choice(len(records), max_samples, replace=False)
        records = [records[i] for i in sorted(indices)]

    def load(item):
        i, row = item
        try:
            if pd.isna(row[genre_col]):
                raise ValueError('missing labels')
            labels = genres(row[genre_col])
            if not labels:
                raise ValueError('empty labels')
            identity = str(row[id_col]).strip() if id_col and pd.notna(row[id_col]) else ''
            url = str(row[url_col]).strip() if url_col and pd.notna(row[url_col]) else ''
            path = None
            if local_col and pd.notna(row[local_col]):
                path = Path(str(row[local_col]))
                if not path.is_absolute():
                    path = (Path(image_dir) if image_dir else Path(csv).parent) / path
            elif image_dir and identity:
                key = identity.removeprefix('tt').removesuffix('.0').lstrip('0')
                path = image_index.get(identity, image_index.get(key))
            if path is None:
                if not url.startswith(('http://', 'https://')):
                    raise ValueError('no local image or valid poster URL')
                path = cache / f'{digest(url)}.jpg'
                if not path.exists():
                    response = requests.get(url, timeout=(10, 30))
                    response.raise_for_status()
                    # Decode before persisting; error pages must not become images.
                    from io import BytesIO
                    with Image.open(BytesIO(response.content)) as im:
                        import tempfile
                        with tempfile.NamedTemporaryFile(dir=cache, suffix='.png', delete=False) as tmp:
                            temp_path = Path(tmp.name)
                        try:
                            im.convert('RGB').save(temp_path, format='PNG')
                            temp_path.replace(path)
                        finally:
                            temp_path.unlink(missing_ok=True)
            with Image.open(path) as im:
                rgb = im.convert('RGB')
                sha = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            return {'source_row': i, 'movie_id': identity, 'image_path': str(path.resolve()),
                    'image_sha256': sha, 'genres': labels, 'poster_url': url}, None
        except Exception as exc:
            return None, {'source_row': i, 'reason': str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = list(tqdm(pool.map(load, enumerate(records)), total=len(records), desc='Posters'))
    kept, excluded, seen_images, seen_ids = [], [], set(), set()
    for row, error in loaded:
        if error:
            excluded.append(error)
            continue
        if row['image_sha256'] in seen_images or (row['movie_id'] and row['movie_id'] in seen_ids):
            excluded.append({'source_row': row['source_row'], 'reason': 'duplicate image or movie ID'})
            continue
        seen_images.add(row['image_sha256'])
        if row['movie_id']:
            seen_ids.add(row['movie_id'])
        kept.append(row)
    pd.DataFrame(excluded, columns=['source_row', 'reason']).to_csv(out/'excluded.csv', index=False)
    if len(kept) < 10:
        raise ValueError(f'Only {len(kept)} usable unique posters; see {out}/excluded.csv')
    frame = pd.DataFrame(kept).sample(frac=1, random_state=seed).reset_index(drop=True)
    chunks = np.array_split(np.arange(len(frame)), 5)
    frame['split'] = 'train'
    frame.loc[chunks[3], 'split'] = 'validation'
    frame.loc[chunks[4], 'split'] = 'test'
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(frame.genres).astype(np.int32)
    if y.shape[1] < 2:
        raise ValueError('Expected multilabel data with at least two genres.')
    frame.to_csv(out/'split_manifest.csv', index=False)
    write_json(out/'classes.json', mlb.classes_.tolist())
    counts = pd.DataFrame({'genre': mlb.classes_})
    for split in ['train', 'validation', 'test']:
        counts[split] = y[frame.split == split].sum(axis=0)
    counts.to_csv(out/'label_counts.csv', index=False)
    write_json(out/'data_summary.json', {'csv_rows': len(df), 'attempted': len(records),
               'usable_unique': len(frame), 'excluded': len(excluded), 'pilot': bool(max_samples)})
    print(f'{len(frame)} usable posters; {len(excluded)} exclusions. See label_counts.csv.', flush=True)
    return frame, y, mlb.classes_.tolist()


def prompt_for(classes):
    return f'''You are an expert art director and visual analyst.
Your task is to predict a movie's genres based strictly on the visual composition of its poster.

Step 1: Analyze the visual elements, including the color palette, lighting (e.g., dark/moody vs. bright), typography (e.g., distressed vs. elegant), and iconography/props.
Step 2: Based on this visual evidence, select 1 to 3 genres that best fit.

Rules:
- You must choose ONLY from this exact list: {', '.join(classes)}.
- Ignore your outside knowledge of the movie's plot.
- Ignore the meaning of titles or taglines; evaluate only the aesthetic style of the fonts.

Output your response strictly as a JSON object with the following structure. Do not include markdown formatting or outside text:
{{
  "visual_analysis": "A brief 1-2 sentence description of the visual cues you observed.",
  "genres": ["Genre1", "Genre2"]
}}'''


def features(name, frame, prompt, args, out):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText, CLIPModel, BitsAndBytesConfig
    from vlm import extract_embeddings
    from compare_qwen8b_clip import QwenFeatureForward, extract_clip_embeddings
    if not torch.cuda.is_available():
        raise RuntimeError('A working CUDA PyTorch installation is required; run --check-environment.')
    dtype = torch.bfloat16 if name != 'clip' else torch.float16
    signature = dict(model=MODELS[name], prompt=prompt, pixels=args.pixels,
                     dtype=str(dtype), precision=args.precision if name != 'clip' else 'fp16',
                     transformers=importlib.metadata.version('transformers'),
                     extractor_sha256=digest(Path(__import__('vlm').__file__).read_text()),
                     comparison_sha256=digest(Path(__import__('compare_qwen8b_clip').__file__).read_text()),
                     images=frame.image_sha256.tolist(), batch_size=args.batch_size, format=2)
    key = digest(json.dumps(signature, sort_keys=True))[:20]
    cache = out / 'features' / f'{name}_{key}'
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache/'metadata.json', signature)
    # Shards reduce filesystem overhead, while preserving the original extractor.
    shards = [(i, min(i+args.shard_size, len(frame))) for i in range(0, len(frame), args.shard_size)]
    pending = []
    for i,j in shards:
        path = cache/f'{i:08d}_{j:08d}.npy'
        if path.exists():
            value = np.load(path, allow_pickle=False)
            if value.ndim != 2 or len(value) != j-i or not np.isfinite(value).all():
                raise ValueError(f'Invalid feature cache: {path}')
        else:
            pending.append((i,j))
    model = processor = None
    if pending:
        print(f'Loading {MODELS[name]} ({len(pending)} uncached shards)', flush=True)
        if name == 'clip':
            model = CLIPModel.from_pretrained(MODELS[name], torch_dtype=dtype).to('cuda')
            processor = AutoProcessor.from_pretrained(MODELS[name])
        else:
            kwargs = dict(torch_dtype=dtype, device_map={'': 0}, attn_implementation='sdpa')
            if args.precision == '4bit':
                kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
                    bnb_4bit_quant_type='fp4', bnb_4bit_compute_dtype=dtype)
            model = QwenFeatureForward(AutoModelForImageTextToText.from_pretrained(MODELS[name], **kwargs))
            processor = AutoProcessor.from_pretrained(MODELS[name], min_pixels=args.pixels, max_pixels=args.pixels)
            processor.tokenizer.padding_side = 'left'
        model.eval().requires_grad_(False)
    try:
        for i,j in tqdm(pending, desc=f'{name} shards'):
            batch = frame.iloc[i:j]
            if name == 'clip':
                array, labels = extract_clip_embeddings(model, processor, batch, batch_size=args.clip_batch_size)
            else:
                array, labels = extract_embeddings(model, processor, batch, prompt, batch_size=args.batch_size)
            if not np.array_equal(labels, np.asarray(batch.labels.tolist())):
                raise ValueError('Feature/label alignment error.')
            if not np.isfinite(array).all():
                raise ValueError('Non-finite embeddings; no cache written.')
            temp = cache/f'{i:08d}_{j:08d}.tmp'
            with temp.open('wb') as f:
                np.save(f, array)
            temp.replace(cache/f'{i:08d}_{j:08d}.npy')
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
    return np.concatenate([np.load(cache/f'{i:08d}_{j:08d}.npy', allow_pickle=False) for i,j in shards])


def score(y, pred):
    return {'micro_f1': f1_score(y,pred,average='micro',zero_division=0),
            'macro_f1': f1_score(y,pred,average='macro',zero_division=0),
            'subset_accuracy': accuracy_score(y,pred), 'hamming_loss': hamming_loss(y,pred)}


def fit_heads(x, y, frame, classes, args, out, encoder):
    tr, va, te = [np.flatnonzero(frame.split.to_numpy() == s) for s in ['train','validation','test']]
    rows = []
    for head in args.heads:
        if head == 'lr':
            scaler = StandardScaler().fit(x[tr])
            train, val, test = [scaler.transform(x[ix]) for ix in [tr,va,te]]
            candidates = [.1,.3,1,3]
        else:
            train, val, test = x[tr], x[va], x[te]
            candidates = [(128,), (256,), (128,64)]
        best, best_score, selected = None, -1., None
        tuning = []
        for candidate in candidates:
            if head == 'lr':
                clf = OneVsRestClassifier(LogisticRegression(C=candidate, solver='lbfgs', max_iter=300,
                        tol=1e-3, class_weight='balanced'), n_jobs=1)
            else:
                clf = MLPClassifier(hidden_layer_sizes=candidate, max_iter=args.mlp_max_iter, random_state=args.seed)
            clf.fit(train, y[tr])
            value = score(y[va], clf.predict(val))['micro_f1']
            tuning.append({'candidate':candidate, 'validation_micro_f1':value})
            print(f'{encoder}/{head} {candidate}: validation micro-F1={value:.4f}', flush=True)
            if value > best_score:
                best, best_score, selected = clf, value, candidate
        pred = best.predict(test).astype(np.int32)
        np.savez_compressed(out/f'{encoder}_{head}_predictions.npz', y_true=y[te], y_pred=pred,
                            source_row=frame.iloc[te].source_row.to_numpy(), classes=np.array(classes))
        pd.DataFrame({'genre':classes, 'test_support':y[te].sum(0),
                      'f1':f1_score(y[te],pred,average=None,zero_division=0)}).to_csv(out/f'{encoder}_{head}_per_class.csv',index=False)
        write_json(out/f'{encoder}_{head}_tuning.json', tuning)
        metrics = score(y[te], pred)
        rows.append(dict(encoder=encoder, head=head, seed=args.seed, pilot=bool(args.pilot_per_split),
                         selected=str(selected), validation_micro_f1=best_score, **metrics))
    return rows



def validated_frame(frame, classes, out, poster_dir=None):
    """Keep every row and its split; fail on bad images rather than resplitting."""
    frame = frame.copy().reset_index(drop=True)
    frame['split'] = frame['split'].replace({'val': 'validation'})
    if set(frame.split) != {'train', 'validation', 'test'}:
        raise ValueError('Manifest must contain train, validation, and test splits only.')
    if 'genres' not in frame:
        if 'Genre' not in frame:
            if 'labels' not in frame or classes is None:
                raise ValueError('Manifest needs Genre/genres or labels plus --original-classes.')
            labels = frame.labels.map(lambda x: ast.literal_eval(x) if isinstance(x,str) else x)
            if any(len(x) != len(classes) for x in labels):
                raise ValueError('Manifest label width does not match classes.json.')
            frame['genres'] = [[c for c,v in zip(classes, row) if v] for row in labels]
        else:
            # Exact parsing convention used by dataset.prepare_data.
            frame['genres'] = frame.Genre.map(lambda x: str(x).split(', '))
    else:
        frame['genres'] = frame.genres.map(lambda x: genres(x) if isinstance(x,str) else list(x))
    if classes is None:
        classes = sorted({c for row in frame.genres for c in row})
    unknown = {c for row in frame.genres for c in row} - set(classes)
    if unknown:
        raise ValueError(f'Manifest has unknown genres: {unknown}')
    mlb = MultiLabelBinarizer(classes=classes)
    y = mlb.fit_transform(frame.genres).astype(np.int32)
    hashes, paths = [], []
    for row in tqdm(frame.to_dict('records'), desc='Validating fixed split'):
        path = Path(str(row['image_path']))
        if poster_dir is not None and (Path(poster_dir)/path.name).is_file():
            path = Path(poster_dir)/path.name
        if not path.is_file():
            raise FileNotFoundError(f'Preserving splits: missing {path}. Restore the poster or set --poster-dir.')
        with Image.open(path) as im:
            rgb = im.convert('RGB')
            sha = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        if row.get('image_sha256') and pd.notna(row['image_sha256']) and row['image_sha256'] != sha:
            raise ValueError(f'Poster content changed: {path}')
        paths.append(str(path.resolve())); hashes.append(sha)
    frame['image_path'] = paths
    frame['image_sha256'] = hashes
    frame['labels'] = y.tolist()
    if 'source_row' not in frame:
        frame['source_row'] = frame.get('movie_id', pd.Series(np.arange(len(frame))))
    # Audit without altering historical membership, including cross-split duplicates.
    duplicates = frame[frame.duplicated('image_sha256', keep=False)]
    duplicates.to_csv(out/'duplicate_audit.csv',index=False)
    if len(duplicates):
        print(f'WARNING: {len(duplicates)} rows share poster images; preserved for split compatibility.',flush=True)
    return frame, y, list(classes)


def save_data(frame, y, classes, out):
    frame.to_csv(out/'split_manifest.csv', index=False)
    write_json(out/'classes.json', classes)
    counts = pd.DataFrame({'genre': classes})
    sizes = {}
    for split in ['train','validation','test']:
        mask = frame.split == split
        counts[split] = y[mask].sum(0)
        sizes[split] = int(mask.sum())
    counts.to_csv(out/'label_counts.csv',index=False)
    write_json(out/'split_sizes.json',sizes)
    print('Split sizes:',sizes,flush=True)


def prepare_check(check, args, out):
    manifest = out/'split_manifest.csv'
    if args.resume and manifest.exists():
        frame,y,classes = validated_frame(pd.read_csv(manifest),
            json.loads((out/'classes.json').read_text()),out)
    elif check == '2':
        if args.original_manifest:
            classes = json.loads(args.original_classes.read_text()) if args.original_classes else None
            frame,y,classes = validated_frame(pd.read_csv(args.original_manifest), classes,out,args.poster_dir)
        else:
            from dataset import prepare_data
            chunks, mlb = prepare_data(str(args.original_csv),str(args.poster_dir),args.seed)
            frame = pd.concat([part.assign(split=split) for part,split in zip(chunks,
                ['train','train','train','validation','test'])],ignore_index=True)
            frame,y,classes = validated_frame(frame,mlb.classes_.tolist(),out)
            print('Historical split reproduced only if CSV and available posters match the old run.',flush=True)
    else:
        csv = args.kaggle_csv
        if csv is None:
            if not args.download_kaggle:
                raise ValueError('Check 3 requires --kaggle-csv or --download-kaggle.')
            import kagglehub
            root = Path(kagglehub.dataset_download('neha1703/movie-genre-from-its-poster'))
            files = sorted(root.rglob('*.csv'))
            if len(files) != 1:
                raise ValueError(f'Specify --kaggle-csv; candidates: {files}')
            csv = files[0]
        frame,y,classes = prepare(csv,args.kaggle_image_dir,out,args.seed,0,args.download_workers)
        frame['labels'] = y.tolist()
    if args.pilot_per_split and not (args.resume and manifest.exists()):
        # Preserve a 3:1:1 pilot and the original membership of each split.
        indices = []
        for split,n in [('train',3),('validation',1),('test',1)]:
            indices.extend(np.flatnonzero(frame.split.to_numpy()==split)[:n*args.pilot_per_split])
        frame = frame.iloc[indices].reset_index(drop=True); y = y[indices]
    if any((frame.split==split).sum()==0 for split in ['train','validation','test']):
        raise ValueError('Empty split.')
    save_data(frame,y,classes,out)
    return frame,y,classes


def run_resnet_60_20_20(frame, y, classes, args, out):
    """Reuse repository dataset; fix its 80/20 loop to honor a validation set."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import models, transforms
    from resnet import MoviePosterDataset
    from config import set_seed
    set_seed(args.seed)
    transform = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    loaders = {}
    for split in ['train','validation','test']:
        part = frame.loc[frame.split==split].reset_index(drop=True)
        loaders[split] = DataLoader(MoviePosterDataset(part,transform),
            batch_size=args.resnet_batch_size,shuffle=(split=='train'),num_workers=args.workers,
            pin_memory=True)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features,len(classes))
    model = model.to('cuda')
    optimizer = torch.optim.Adam(model.parameters(),lr=args.resnet_lr)
    loss_fn = nn.BCEWithLogitsLoss()

    def evaluate(split):
        model.eval(); predictions, targets = [], []
        with torch.inference_mode():
            for images, labels in loaders[split]:
                predictions.append((model(images.to('cuda',non_blocking=True)).sigmoid() > .5).cpu().numpy())
                targets.append(labels.numpy())
        return np.concatenate(targets).astype(np.int32), np.concatenate(predictions).astype(np.int32)

    best, best_epoch, history = -1., 0, []
    try:
        for epoch in range(1,args.epochs+1):
            model.train(); total_loss, total = 0., 0
            for images,labels in tqdm(loaders['train'],desc=f'ResNet epoch {epoch}/{args.epochs}'):
                images,labels = images.to('cuda',non_blocking=True),labels.to('cuda',non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(images),labels)
                loss.backward(); optimizer.step()
                total_loss += loss.item()*len(labels); total += len(labels)
            truth,pred = evaluate('validation')
            metrics = score(truth,pred)
            history.append(dict(epoch=epoch,train_loss=total_loss/total,
                **{f'validation_{k}':v for k,v in metrics.items()}))
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            if metrics['micro_f1'] > best:
                best, best_epoch = metrics['micro_f1'], epoch
                checkpoint = out/'resnet_best.tmp'
                torch.save({'model':model.state_dict(),'epoch':epoch,'validation_micro_f1':best,
                            'classes':classes},checkpoint)
                checkpoint.replace(out/'resnet_best.pt')
            print(f'ResNet epoch {epoch}: validation micro-F1={metrics["micro_f1"]:.4f}',flush=True)
        checkpoint = torch.load(out/'resnet_best.pt',map_location='cuda',weights_only=True)
        model.load_state_dict(checkpoint['model'])
        truth,pred = evaluate('test')
        expected = y[frame.split=='test']
        if not np.array_equal(truth,expected):
            raise ValueError('ResNet test ordering mismatch.')
        np.savez_compressed(out/'resnet18_predictions.npz',y_true=truth,y_pred=pred,
            source_row=frame.loc[frame.split=='test','source_row'].to_numpy(),classes=np.array(classes))
        pd.DataFrame({'genre':classes,'test_support':truth.sum(0),
            'f1':f1_score(truth,pred,average=None,zero_division=0)}).to_csv(out/'resnet18_per_class.csv',index=False)
        return dict(encoder='resnet18',head='end_to_end',seed=args.seed,
            pilot=bool(args.pilot_per_split),selected=f'epoch={best_epoch}',validation_micro_f1=best,
            **score(truth,pred))
    finally:
        del model,optimizer
        gc.collect(); torch.cuda.empty_cache()


def report(rows, out, metric='micro_f1'):
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError('No completed results to report.')
    if metric not in df or df[metric].isna().any():
        raise ValueError(f'Metric {metric} not available for every row.')
    df.to_csv(out/'results.csv',index=False)
    cols = ['encoder','head',metric,'subset_accuracy']
    table = df[cols].copy()
    readable = table.to_string(index=False,float_format=lambda x:f'{x:.4f}')
    (out/'results.txt').write_text(readable+'\n')
    lines = ['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in table.to_dict('records'):
        lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row.values())+' |')
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ax = df.set_index(['encoder','head'])[[metric,'subset_accuracy']].plot.bar(
        figsize=(max(8,len(df)*1.2),5),ylim=(0,1),rot=30)
    ax.set_ylabel('Test score'); ax.set_xlabel('Model / head')
    ax.set_title('PILOT results' if df.get('pilot',pd.Series([False])).any() else 'Held-out test results')
    plt.tight_layout(); plt.savefig(out/'results.png',dpi=180); plt.close()
    display = table.copy()
    for c in [metric,'subset_accuracy']:
        display[c] = display[c].map(lambda v:f'{v:.4f}')
    fig,ax = plt.subplots(figsize=(11,max(2,len(display)*.45+1)))
    ax.axis('off')
    artist = ax.table(cellText=display.values,colLabels=display.columns,loc='center')
    artist.auto_set_font_size(False); artist.set_fontsize(10); artist.scale(1,1.5)
    fig.tight_layout(); fig.savefig(out/'table.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    print(readable,flush=True)


def environment():
    import torch
    import torchvision
    info = dict(platform=platform.platform(),machine=platform.machine(),torch=torch.__version__,
                torchvision=torchvision.__version__,cuda=torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use a Spark-compatible NVIDIA PyTorch/torchvision environment.')
    info.update(gpu=torch.cuda.get_device_name(0),compute_capability=torch.cuda.get_device_capability(0))
    # Exercise CUDA kernels to catch a wheel lacking support for this GPU.
    x = torch.ones((32,32),device='cuda',dtype=torch.bfloat16)
    _ = (x@x).sum().item()
    print(json.dumps(info,indent=2),flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check',choices=['2','3','both'],default='both')
    p.add_argument('--original-csv',type=Path,default=Path('movies.csv'))
    p.add_argument('--poster-dir',type=Path,default=Path('posters'))
    p.add_argument('--original-manifest',type=Path)
    p.add_argument('--original-classes',type=Path)
    p.add_argument('--kaggle-csv',type=Path)
    p.add_argument('--kaggle-image-dir',type=Path)
    p.add_argument('--download-kaggle',action='store_true')
    p.add_argument('--models-2',nargs='+',choices=list(MODELS),default=list(MODELS))
    p.add_argument('--models-3',nargs='+',choices=list(MODELS)+['resnet18'],default=['qwen4b','resnet18'])
    p.add_argument('--heads',nargs='+',choices=['lr','mlp'],default=['lr','mlp'])
    p.add_argument('--seed',type=int,default=50)
    p.add_argument('--precision',choices=['bf16','4bit'],default='bf16')
    p.add_argument('--batch-size',type=int,default=1,help='Qwen batch size')
    p.add_argument('--clip-batch-size',type=int,default=64)
    p.add_argument('--shard-size',type=int,default=128)
    p.add_argument('--pixels',type=int,default=256*28*28)
    p.add_argument('--mlp-max-iter',type=int,default=500)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--resnet-lr',type=float,default=1e-4)
    p.add_argument('--resnet-batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=2,help='ResNet data-loader workers; 0 allowed')
    p.add_argument('--download-workers',type=int,default=8)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--pilot-per-split',type=int,default=0)
    p.add_argument('--plot-metric',choices=['micro_f1','macro_f1'],default='micro_f1')
    p.add_argument('--output-dir',type=Path,default=Path('outputs'))
    p.add_argument('--resume',type=Path,help='Existing timestamped RUN directory')
    p.add_argument('--report',type=Path,help='Existing check_2 or check_3 folder; print table and redraw PNGs')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--check-environment',action='store_true')
    args = p.parse_args()
    if args.report:
        report(pd.read_csv(args.report/'results.csv').to_dict('records'),args.report,args.plot_metric)
        return
    if args.check_environment:
        environment(); return
    if min(args.batch_size,args.clip_batch_size,args.shard_size,args.pixels,args.mlp_max_iter,
           args.epochs,args.resnet_batch_size,args.download_workers,args.cpu_threads) < 1:
        p.error('Batch sizes, shard size, pixels, epochs, iterations and thread counts must be positive.')
    if args.workers < 0 or args.pilot_per_split < 0 or args.resnet_lr <= 0:
        p.error('workers/pilot must be nonnegative and resnet-lr positive.')
    config = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()
              if k not in ['resume','output_dir','report','check_environment','prepare_only']}
    if args.resume:
        out = args.resume
        if not (out/'arguments.json').is_file():
            p.error('Resume folder must contain arguments.json.')
        previous = json.loads((out/'arguments.json').read_text())
        if previous != config:
            changed = [k for k in config if previous.get(k)!=config[k]]
            p.error(f'Resume requires the same experiment arguments; changed: {changed}')
    else:
        out = args.output_dir / ('sanity_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/'arguments.json',config)
    print(f'RUN DIRECTORY: {out.resolve()}',flush=True)
    write_json(out/'run_status.json',{'status':'running'})
    versions = {}
    for package in ['torch','torchvision','transformers','qwen-vl-utils','accelerate','bitsandbytes','numpy','pandas','scikit-learn']:
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = 'not installed'
    write_json(out/'versions.json',versions)
    from config import set_seed
    set_seed(args.seed)
    if not args.prepare_only:
        write_json(out/'environment.json',environment())
    try:
        for check in (['2','3'] if args.check=='both' else [args.check]):
            dest = out/f'check_{check}'; dest.mkdir(exist_ok=True)
            frame,y,classes = prepare_check(check,args,dest)
            if args.prepare_only: continue
            prompt = prompt_for(classes); (dest/'prompt.txt').write_text(prompt)
            models = args.models_2 if check=='2' else args.models_3
            rows = pd.read_csv(dest/'results.csv').to_dict('records') if args.resume and (dest/'results.csv').exists() else []
            for encoder in dict.fromkeys(models):
                completed = {r['head'] for r in rows if r['encoder']==encoder}
                requested = {'end_to_end'} if encoder=='resnet18' else set(args.heads)
                if requested.issubset(completed):
                    print(f'Skipping completed {encoder}',flush=True); continue
                start = time.perf_counter()
                set_seed(args.seed)
                if encoder=='resnet18':
                    results = [run_resnet_60_20_20(frame,y,classes,args,dest)]
                else:
                    x = features(encoder,frame,prompt,args,dest)
                    with threadpool_limits(limits=args.cpu_threads):
                        results = fit_heads(x,y,frame,classes,args,dest,encoder)
                    del x; gc.collect()
                for row in results:
                    row.update(check=check,precision=args.precision if encoder.startswith('qwen') else ('fp16' if encoder=='clip' else 'fp32'),
                        elapsed_seconds=time.perf_counter()-start)
                rows = [r for r in rows if r['encoder']!=encoder]+results
                report(rows,dest,args.plot_metric)
        write_json(out/'run_status.json',{'status':'prepared' if args.prepare_only else 'complete'})
    except Exception as exc:
        write_json(out/'run_status.json',{'status':'failed','error':str(exc)})
        raise
    print(f'Done. Outputs: {out.resolve()}',flush=True)


if __name__ == '__main__':
    main()
