import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from tqdm import tqdm

import load_data as loader
from datasets import Data_Sampler, TrainDataset_All, TrainDataset_Com
from network import Network
from Nmetrics import evaluate
from utils import clustering


# Tune defaults here. Every value can also be overridden from the command line.
DEFAULTS = {
    "dataset_name": "",
    "missrate": 0.5,
    "seed": 12,
    "batch_size": 512,
    "Batch_Rob": 512,
    "lr_pre": 5e-4,
    "lr_align": 1e-5,
    "pretrain_epochs": 200,
    "ProtoRobs_epochs": 100,
    "feature_dim": 256,
    # Eq. (23): K_proto = proto_per_cluster * K_class.
    "proto_per_cluster": 1,
    # Number of complete-view samples used to build per-view ranking references.
    "rank_ref_samples": 10,
    # Eq. (12), Eq. (33), Eq. (41).
    "tau": 1,
    # Eq. (14), Eq. (18).
    "snn_k": 10,
    "snn_threshold": 0.4,
    # Eq. (34): truncation order of the robust prototype alignment loss.
    "robust_t": 3,
    # L = L_REC + alpha * L_SDC + beta * L_PA.
    "alpha_sdc": 0,
    "beta_pa": 0.001,
    "i_d": 1,
}

DATASET_ORDER = [
    "Animal",
    "Leaves100",
    "ALOI_100",
    "Reuters_21578",
    "Digit4k",
    "Sources3",
    "News20",
    "ACM3025",
    "AWA",
    "BBC",
    "BBCSport",
    "BBCSport_2View1",
    "Caltech101_20",
    "Caltech101_7",
    "Caltech101_7_6Views",
    "CiteSeer",
    "COIL100",
    "COIL20",
    "CUB_GoogLeNet_Doc2Vec_C10",
    "EMNIST_digits_4Views",
    "ESP_Game",
    "Flower17",
    "Food_101",
    "HandWritten",
    "HDigit",
    "LandUse_21",
    "Mfeat",
    "MNIST_3Views",
    "MSRC_v6",
    "MSRC",
    "MSRC_v1",
    "NUS_WIDE",
    "ORL",
    "PIE_face_10",
    "Prokaryotic",
    "Reuters",
    "Scene_15",
    "ThreeRing",
    "TwoMoon",
    "UCI_Digit6",
    "USPS",
    "VGGFace2_50",
    "WebKB",
    "WikipediaArticles",
    "Yale",
    "YaleB",
    "Youtube",
    "YouTubeFace10_4Views",
]

i_d = {idx: name for idx, name in enumerate(DATASET_ORDER)}


PROJECT_ROOT = Path(__file__).resolve().parents[1]
loader.ROOT_DIR = PROJECT_ROOT
loader.path = str(PROJECT_ROOT / "Dataset")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def print_training_args(args, stage_name):
    if getattr(args, "quiet", False):
        return
    parts = []
    for key in sorted(vars(args).keys()):
        parts.append(f"{key}={getattr(args, key)}")
    print(f"[{stage_name} Params] " + " | ".join(parts))


def collect_features(model, args, device, X, Y, batch_size):
    feature_list = [[] for _ in range(args.V)]
    dataset = TrainDataset_Com(X, Y)
    sampler = Data_Sampler(dataset, shuffle=False, batch_size=batch_size, drop_last=False)
    loader_all = torch.utils.data.DataLoader(dataset=dataset, batch_sampler=sampler)

    model.eval()
    with torch.no_grad():
        for xs, _ in tqdm(
            loader_all,
            desc="CollectingFeatures",
            dynamic_ncols=True,
            disable=getattr(args, "quiet", False),
        ):
            for v in range(args.V):
                xs[v] = torch.squeeze(xs[v]).to(device)
            zs, _ = model(xs)
            for v in range(args.V):
                feature_list[v].extend(zs[v].detach().cpu().tolist())
    model.train()

    for v in range(args.V):
        feature_list[v] = torch.tensor(feature_list[v], dtype=torch.float32)
    return feature_list


def normalize_rows(x):
    return x / x.norm(dim=1, keepdim=True).clamp(min=1e-8)


def build_shared_neighbor_relation(z_norm, miss_vec, num_views, snn_k, threshold):
    """Build SNN labels using only the views jointly observed by each pair.

    A pair sharing one view uses that view's SNN score; a pair sharing multiple
    views uses their mean score. Pairs sharing no observed view are incomparable
    and must not be treated as structural negatives.
    """
    B = z_norm[0].shape[0]
    device = z_norm[0].device
    evidence = torch.zeros(B, B, device=device)
    common_count = torch.zeros(B, B, device=device)

    for r in range(num_views):
        obs_idx = torch.where(miss_vec[r] == 1)[0]
        n_obs = len(obs_idx)
        if n_obs <= 1:
            continue

        k_eff = min(int(snn_k), n_obs - 1)
        if k_eff <= 0:
            continue

        h = z_norm[r][obs_idx]
        sim = torch.mm(h, h.t())
        sim.fill_diagonal_(-float("inf"))
        nn_idx = torch.topk(sim, k=k_eff, dim=1).indices

        neighbor_mask = torch.zeros(n_obs, n_obs, device=device)
        neighbor_mask.scatter_(1, nn_idx, 1.0)
        shared_ratio = torch.mm(neighbor_mask, neighbor_mask.t()) / float(k_eff)

        rows = obs_idx.unsqueeze(1).expand(n_obs, n_obs)
        cols = obs_idx.unsqueeze(0).expand(n_obs, n_obs)
        evidence[rows, cols] += shared_ratio
        common_count[rows, cols] += 1.0

    comparable = common_count > 0
    score = torch.where(
        comparable,
        evidence / common_count.clamp(min=1.0),
        torch.zeros_like(evidence),
    )
    relation = comparable & (score >= float(threshold))
    relation.fill_diagonal_(False)
    comparable.fill_diagonal_(False)
    return relation, comparable


def compute_structure_aware_losses(z, miss_vec, args):
    """Multi-positive contrastive loss: hard same-sample positives plus SNN positives.

    For each directed view pair (v, u), anchors need only view v and candidates
    need only view u. Each anchor's positive set is
    {same sample in view u} union {SNN neighbors}. Per-anchor loss averages over
    all positives of every valid source-view anchor. The pairwise SNN score is
    structural labels are averaged over jointly observed views. Pairs with no
    jointly observed view are excluded from the structural denominator.
    """
    device = z[0].device
    z_norm = [normalize_rows(z[v]) for v in range(args.V)]
    with torch.no_grad():
        relation, comparable = build_shared_neighbor_relation(
            z_norm=z_norm,
            miss_vec=miss_vec,
            num_views=args.V,
            snn_k=args.snn_k,
            threshold=args.snn_threshold,
        )

    loss_sdc = torch.tensor(0.0, device=device)

    for v in range(args.V):
        obs_v = miss_vec[v] == 1
        for u in range(args.V):
            if u == v:
                continue

            obs_u = miss_vec[u] == 1
            anchor_idx = torch.where(obs_v)[0]
            candidate_idx = torch.where(obs_u)[0]
            if len(anchor_idx) == 0 or len(candidate_idx) == 0:
                continue

            logits = torch.mm(z_norm[v][anchor_idx], z_norm[u][candidate_idx].t()) / args.tau
            # Hard positives: same sample in view u.
            col_of_sample = torch.full((z[0].shape[0],), -1, device=device, dtype=torch.long)
            col_of_sample[candidate_idx] = torch.arange(len(candidate_idx), device=device)
            target_cols = col_of_sample[anchor_idx]
            valid_same = target_cols >= 0
            same_mask = torch.zeros_like(logits, dtype=torch.bool)
            rows = torch.arange(len(anchor_idx), device=device)[valid_same]
            same_mask[rows, target_cols[valid_same]] = True

            # SNN structural positives on top of the hard positives.
            structural_mask = relation[anchor_idx][:, candidate_idx]
            comparable_mask = comparable[anchor_idx][:, candidate_idx]
            pos_mask = same_mask | structural_mask
            candidate_mask = same_mask | comparable_mask

            # Average over hard/SNN positives per anchor, then over all
            # source-view anchors that have at least one valid positive.
            pos_count = pos_mask.sum(dim=1).float()
            valid_anchor = pos_count > 0
            if not valid_anchor.any():
                continue

            valid_logits = logits[valid_anchor]
            valid_candidates = candidate_mask[valid_anchor]
            valid_positives = pos_mask[valid_anchor]
            masked_logits = valid_logits.masked_fill(
                ~valid_candidates,
                torch.finfo(valid_logits.dtype).min,
            )
            log_probs = F.log_softmax(masked_logits, dim=1)
            positive_log_probs = torch.where(
                valid_positives,
                log_probs,
                torch.zeros_like(log_probs),
            )
            per_anchor = -positive_log_probs.sum(dim=1) / pos_count[valid_anchor]
            loss_sdc = loss_sdc + per_anchor.mean()

    return loss_sdc


def robust_prototype_alignment_loss(prototypes, tau, t_order):
    """Rank-corresponded robust prototype contrastive loss."""
    num_views = len(prototypes)
    proto_norm = [normalize_rows(p) for p in prototypes]
    device = prototypes[0].device
    total = torch.tensor(0.0, device=device)
    num_proto = prototypes[0].shape[0]

    for v in range(num_views):
        for u in range(num_views):
            if u == v:
                continue
            logits = torch.mm(proto_norm[v], proto_norm[u].t()) / tau
            q_diag = torch.diag(F.softmax(logits, dim=1)).clamp(min=1e-12, max=1.0)
            pair_loss = torch.tensor(0.0, device=device)
            for n in range(1, int(t_order) + 1):
                pair_loss = pair_loss + torch.sum(torch.pow(1.0 - q_diag, n) / n) / num_proto
            total = total + pair_loss

    return total


class RankAlignedPrototypeLearner(nn.Module):
    """Independent trainable prototypes initialized by per-view K-means."""

    def __init__(
        self,
        views,
        feature_dim,
        num_clusters,
        proto_per_cluster,
        rank_ref_samples,
        seed,
        quiet,
        pretrained_features,
        missindex,
    ):
        super().__init__()
        self.views = int(views)
        self.d = int(feature_dim)
        self.num_clusters = int(num_clusters)
        self.proto_per_cluster = int(proto_per_cluster)
        self.rank_ref_samples = int(rank_ref_samples)
        self.seed = int(seed)
        self.quiet = bool(quiet)
        self.num_prototypes = self.num_clusters * self.proto_per_cluster

        if self.num_prototypes <= 0:
            raise ValueError("proto_per_cluster must be positive.")
        if self.rank_ref_samples <= 0:
            raise ValueError("rank_ref_samples must be positive.")

        prototypes = []
        for v in tqdm(
            range(self.views),
            desc="InitializingPrototypes",
            dynamic_ncols=True,
            disable=self.quiet,
        ):
            observed_idx = np.where(missindex[:, v] == 1)[0]
            if len(observed_idx) > 0:
                features_v = pretrained_features[v][observed_idx]
            else:
                features_v = pretrained_features[v]

            if features_v.shape[0] < self.num_prototypes:
                features_v = pretrained_features[v]
            if features_v.shape[0] < self.num_prototypes:
                raise ValueError(
                    f"View {v} has {features_v.shape[0]} samples, fewer than "
                    f"{self.num_prototypes} prototypes."
                )

            _, centers = clustering(features_v, self.num_prototypes)
            prototypes.append(centers.detach().cpu().float())

        prototype_tensor = torch.stack(prototypes, dim=0)
        prototype_tensor = self._rank_reorder(
            prototype_tensor,
            pretrained_features,
            missindex,
        )
        # This is a persistent, independent parameter. Adam updates it together
        # with the encoder/decoder parameters during alignment training.
        self.proto_param = nn.Parameter(prototype_tensor)

    def _rank_reorder(self, prototypes, pretrained_features, missindex):
        complete_idx = np.where(missindex.sum(axis=1) == self.views)[0]
        if len(complete_idx) > 0:
            rng = np.random.default_rng(self.seed)
            sample_count = min(self.rank_ref_samples, len(complete_idx))
            selected_idx = rng.choice(complete_idx, size=sample_count, replace=False)
        else:
            selected_idx = np.arange(pretrained_features[0].shape[0])
        selected_idx = torch.as_tensor(selected_idx, dtype=torch.long)

        reordered = []
        for v in tqdm(
            range(self.views),
            desc="RankingPrototypes",
            dynamic_ncols=True,
            disable=self.quiet,
        ):
            reference = pretrained_features[v][selected_idx].cpu().mean(dim=0, keepdim=True)
            reference = F.normalize(reference, dim=1)
            similarities = F.cosine_similarity(
                prototypes[v],
                reference.expand_as(prototypes[v]),
                dim=1,
            )
            order = torch.argsort(similarities, descending=True)
            reordered.append(prototypes[v][order])
        return torch.stack(reordered, dim=0)

    def forward(self):
        return [self.proto_param[v] for v in range(self.views)]


def pretrain(model, opt_pre, args, device, X_com, Y_com, X, Y):
    train_dataset = TrainDataset_Com(X_com, Y_com)
    batch_sampler = Data_Sampler(train_dataset, shuffle=True, batch_size=args.batch_size, drop_last=False)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_sampler=batch_sampler)
    loss_fn = torch.nn.MSELoss()

    for _ in tqdm(
        range(args.pretrain_epochs),
        desc="Pretraining",
        dynamic_ncols=True,
        disable=getattr(args, "quiet", False),
    ):
        for xs, _ in train_loader:
            for v in range(args.V):
                xs[v] = torch.squeeze(xs[v]).to(device)
            opt_pre.zero_grad()
            _, xrs = model(xs)
            loss = sum(loss_fn(xs[v], xrs[v]) for v in range(args.V))
            loss.backward()
            opt_pre.step()

    return collect_features(model, args, device, X, Y, args.batch_size)


def prototype_guided_neighbor_imputation(fea_all, prototypes, missindex, args):
    """Prototype-guided cross-view nearest-neighbor imputation.

    A missing target view is imputed in three stages:
    1. For every observed source view of sample i, select its most similar
       prototype.  Keep the source view v and prototype pk with the largest
       similarity across those views.
    2. Keep samples observed in both v and the missing target view whose nearest
       prototype in v is also pk.
    3. Select the nearest feature to i in v from that pool, then copy its target
       view feature.  Thus no hidden target-view feature is consulted.
    """
    prototypes = [p.detach().cpu() for p in prototypes]
    if prototypes[0].shape[0] != args.K:
        raise ValueError(
            "Prototype-guided neighbor imputation requires one prototype per cluster "
            f"(expected {args.K}, got {prototypes[0].shape[0]})."
        )

    fea_final = [fea_all[v].clone() for v in range(args.V)]
    total_num = fea_final[0].shape[0]
    observed = torch.as_tensor(missindex == 1, dtype=torch.bool)
    fea_norm = [normalize_rows(f) for f in fea_all]
    proto_norm = [normalize_rows(p) for p in prototypes]
    target_means = [
        fea_all[v][observed[:, v]].mean(dim=0)
        for v in range(args.V)
    ]
    sample_idx = torch.arange(total_num)
    relaxed_proto_count = 0
    mean_fallback_count = 0

    for i in tqdm(
        range(total_num),
        desc="NeighborImputing",
        dynamic_ncols=True,
        disable=getattr(args, "quiet", False),
    ):
        source_views = [v for v in range(args.V) if observed[i, v]]
        if not source_views:
            continue

        for miss_v in range(args.V):
            if observed[i, miss_v]:
                continue

            # Select the source view v and its prototype pk with the greatest
            # sample-to-prototype similarity. Each source view contributes only
            # its own most similar prototype, as requested.
            selected_view = None
            selected_proto = None
            selected_score = None
            for source_v in source_views:
                proto_scores = torch.mv(proto_norm[source_v], fea_norm[source_v][i])
                score, proto_idx = torch.max(proto_scores, dim=0)
                if selected_score is None or score > selected_score:
                    selected_view = source_v
                    selected_proto = int(proto_idx.item())
                    selected_score = score

            candidate_idx = torch.where(
                observed[:, miss_v]
                & observed[:, selected_view]
                & (sample_idx != i)
            )[0]
            if len(candidate_idx) == 0:
                fea_final[miss_v][i] = target_means[miss_v]
                mean_fallback_count += 1
                continue

            candidate_proto_scores = torch.mm(
                fea_norm[selected_view][candidate_idx],
                proto_norm[selected_view].t(),
            )
            candidate_proto_idx = torch.argmax(candidate_proto_scores, dim=1)
            same_proto = candidate_proto_idx == selected_proto
            prototype_candidates = candidate_idx[same_proto]

            if len(prototype_candidates) == 0:
                # Retain the cross-view nearest-neighbor rule when no observed
                # candidate belongs to pk, but report that the cluster filter
                # had to be relaxed.
                prototype_candidates = candidate_idx
                relaxed_proto_count += 1

            neighbor_scores = torch.mv(
                fea_norm[selected_view][prototype_candidates],
                fea_norm[selected_view][i],
            )
            best_candidate = prototype_candidates[torch.argmax(neighbor_scores)]
            fea_final[miss_v][i] = fea_all[miss_v][best_candidate]

    if not getattr(args, "quiet", False):
        if relaxed_proto_count:
            print(
                f"[NeighborImputing] relaxed prototype filtering for "
                f"{relaxed_proto_count} missing entries."
            )
        if mean_fallback_count:
            print(
                f"[NeighborImputing] mean-feature fallback for "
                f"{mean_fallback_count} missing entries."
            )
    return fea_final


def train_align(model, proto_learner, opt_align, args, device, X, Y, Miss_vecs, missindex):
    train_dataset = TrainDataset_All(X, Y, Miss_vecs)
    sampler = Data_Sampler(train_dataset, shuffle=True, batch_size=args.Batch_Rob, drop_last=True)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_sampler=sampler)
    recon_loss_fn = torch.nn.MSELoss().to(device)

    for _ in tqdm(
        range(args.ProtoRobs_epochs),
        desc="Aligning&ProtoTraining",
        dynamic_ncols=True,
        disable=getattr(args, "quiet", False),
    ):
        for x, _, miss_vec in train_loader:
            opt_align.zero_grad()
            for v in range(args.V):
                x[v] = torch.squeeze(x[v]).to(device)
                miss_vec[v] = torch.squeeze(miss_vec[v]).to(device)

            z, xr = model(x)
            prototypes = proto_learner()

            rec_losses = []
            for v in range(args.V):
                visible = miss_vec[v] == 1
                if visible.sum() > 0:
                    rec_losses.append(recon_loss_fn(x[v][visible], xr[v][visible]))
            loss_rec = sum(rec_losses) if rec_losses else torch.tensor(0.0, device=device)

            loss_sdc = compute_structure_aware_losses(z, miss_vec, args)
            loss_pa = robust_prototype_alignment_loss(
                prototypes,
                tau=args.tau,
                t_order=args.robust_t,
            )
            total_loss = loss_rec + args.alpha_sdc * loss_sdc + args.beta_pa * loss_pa

            total_loss.backward()
            opt_align.step()

    fea_all = collect_features(model, args, device, X, Y, args.batch_size)
    with torch.no_grad():
        prototypes = proto_learner()
    return prototype_guided_neighbor_imputation(fea_all, prototypes, missindex, args)


def resolve_dataset_name(args):
    if args.dataset_name:
        dataset_name = args.dataset_name
    else:
        if args.i_d not in i_d:
            raise ValueError(f"--i_d must be in [0, {len(DATASET_ORDER) - 1}], or use --i_d -1 for all.")
        dataset_name = i_d[args.i_d]
    if dataset_name not in loader.ALL_data:
        raise KeyError(f"Unknown dataset: {dataset_name}. Available: {list(loader.ALL_data.keys())}")
    return dataset_name


def build_parser():
    parser = argparse.ArgumentParser(description="AAAI_2027_IMVC")
    parser.add_argument("--i_d", type=int, default=DEFAULTS["i_d"])
    parser.add_argument("--dataset_name", type=str, default=DEFAULTS["dataset_name"])
    parser.add_argument("--all_datasets", action="store_true")
    parser.add_argument("--missrate", type=float, default=DEFAULTS["missrate"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--Batch_Rob", type=int, default=DEFAULTS["Batch_Rob"])
    parser.add_argument("--lr_pre", type=float, default=DEFAULTS["lr_pre"])
    parser.add_argument("--lr_align", type=float, default=DEFAULTS["lr_align"])
    parser.add_argument("--pretrain_epochs", type=int, default=DEFAULTS["pretrain_epochs"])
    parser.add_argument("--ProtoRobs_epochs", type=int, default=DEFAULTS["ProtoRobs_epochs"])
    parser.add_argument("--feature_dim", type=int, default=DEFAULTS["feature_dim"])
    parser.add_argument("--proto_per_cluster", type=int, default=DEFAULTS["proto_per_cluster"])
    parser.add_argument("--rank_ref_samples", type=int, default=DEFAULTS["rank_ref_samples"])
    parser.add_argument("--tau", type=float, default=DEFAULTS["tau"])
    parser.add_argument("--snn_k", type=int, default=DEFAULTS["snn_k"])
    parser.add_argument("--snn_threshold", type=float, default=DEFAULTS["snn_threshold"])
    parser.add_argument("--snn_relation_threshold", type=float, default=None)
    parser.add_argument(
        "--robust_t",
        type=int,
        default=DEFAULTS["robust_t"],
        help="Truncation order of the robust prototype alignment loss.",
    )
    parser.add_argument("--alpha_sdc", type=float, default=DEFAULTS["alpha_sdc"])
    parser.add_argument("--beta_pa", type=float, default=DEFAULTS["beta_pa"])
    parser.add_argument(
        "--para_loss",
        type=float,
        nargs=2,
        default=None,
        help="Optional shortcut: [alpha_sdc, beta_pa].",
    )
    return parser


def run_one_dataset(args, dataset_name):
    data_para = loader.ALL_data[dataset_name]
    args.dataset = data_para

    seed_everything(args.seed)
    X, Y, missindex, X_com, Y_com, _, _ = loader.load_data(args.dataset, args.missrate)
    args.V = len(X)
    args.N = len(Y[0])
    args.K = len(np.unique(Y[0]))
    args.view_dims = [int(X[v].shape[1]) for v in range(args.V)]
    if args.proto_per_cluster != 1:
        raise ValueError("This method uses one prototype per cluster; set --proto_per_cluster 1.")
    args.num_prototypes = args.K * args.proto_per_cluster

    if not getattr(args, "quiet", False):
        print("--------missrate: {}--------".format(args.missrate))
        print(
            f"Dataset [{dataset_name}]: feature_dim={args.feature_dim}, "
            f"prototypes={args.num_prototypes}"
        )

    miss_vecs = [missindex[:, v] for v in range(args.V)]

    model = Network(args.V, args.view_dims, args.feature_dim).to(device)
    optimizer_pretrain = torch.optim.Adam(model.parameters(), lr=args.lr_pre)

    print_training_args(args, "Run")
    pretrained_features = pretrain(
        model,
        optimizer_pretrain,
        args,
        device,
        X_com,
        Y_com,
        X,
        Y,
    )

    proto_learner = RankAlignedPrototypeLearner(
        views=args.V,
        feature_dim=args.feature_dim,
        num_clusters=args.K,
        proto_per_cluster=args.proto_per_cluster,
        rank_ref_samples=args.rank_ref_samples,
        seed=args.seed,
        quiet=getattr(args, "quiet", False),
        pretrained_features=pretrained_features,
        missindex=missindex,
    ).to(device)

    # A single optimizer step updates the encoder/decoder and the independent
    # prototype parameters at the same time.
    optimizer_align = torch.optim.Adam(
        list(model.parameters()) + list(proto_learner.parameters()),
        lr=args.lr_align,
    )

    fea_end = train_align(
        model,
        proto_learner,
        optimizer_align,
        args,
        device,
        X,
        Y,
        miss_vecs,
        missindex,
    )
    fea_end = [f.cpu().numpy() for f in fea_end]

    labels = Y[0]
    fea_cluster = fea_end[0]
    for i in range(1, len(fea_end)):
        fea_cluster = np.concatenate((fea_cluster, fea_end[i]), axis=1)
    fea_cluster = np.nan_to_num(fea_cluster, nan=0.0, posinf=1e6, neginf=-1e6)

    pred_final = None
    for _ in tqdm(
        range(1),
        desc="FinalClustering",
        dynamic_ncols=True,
        disable=getattr(args, "quiet", False),
    ):
        estimator = KMeans(n_clusters=args.K)
        estimator.fit(fea_cluster)
        pred_final = estimator.labels_

    acc, nmi, purity, fscore, precision, recall, ari = evaluate(labels, pred_final)
    if getattr(args, "quiet", False):
        print(" ACC  |   NMI   |   F-Score  |    ARI   | Recall   |Precision")
        print(
            "{:.2f} |  {:.2f}  |    {:.2f}   |   {:.2f}  |   {:.2f}  |   {:.2f}  ".format(
                acc * 100,
                nmi * 100,
                fscore * 100,
                ari * 100,
                recall * 100,
                precision * 100,
            )
        )
    else:
        print("------------------------------------------RESULT END-------------------------------------------")
        print(" ACC  |   NMI   |   F-Score  |    ARI   | Recall   |Precision")
        print(
            "{:.2f} |  {:.2f}  |    {:.2f}   |   {:.2f}  |   {:.2f}  |   {:.2f}  ".format(
                acc * 100,
                nmi * 100,
                fscore * 100,
                ari * 100,
                recall * 100,
                precision * 100,
            )
        )
        print("-----------------------------------------------------------------------------------------------")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.snn_relation_threshold is not None:
        args.snn_threshold = args.snn_relation_threshold
    if args.para_loss is not None:
        args.alpha_sdc = args.para_loss[0]
        args.beta_pa = args.para_loss[1]

    if args.all_datasets or args.i_d == -1:
        dataset_names = list(DATASET_ORDER)
    else:
        dataset_names = [resolve_dataset_name(args)]

    for dataset_name in dataset_names:
        run_one_dataset(args, dataset_name)


if __name__ == "__main__":
    main()
