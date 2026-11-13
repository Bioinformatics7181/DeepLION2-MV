# -------------------------------------------------------------------------
# Name: network_after_mv.py
# Coding: utf8
# Intro: Multi-view DeepLION2 with conservative residual adapters.
# -------------------------------------------------------------------------

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as Data
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score, matthews_corrcoef, recall_score

import utils


class DeepLION2MV(nn.Module):
    """
    DeepLION2MV keeps the original DeepLION2 sequence backbone unchanged
    and adds V/J and function branches as small residual adapters AFTER
    the sparse self-attention output.

    Supported ablation modes:
    - seq        : sequence only
    - seq_vj     : sequence + V/J
    - seq_fun    : sequence + function
    - seq_vj_fun : sequence + V/J + function
    """

    def __init__(
        self,
        tcr_num=100,
        aa_num=24,
        feature_num=15,
        kernel_size=None,
        filter_num=None,
        attention_head_num=1,
        attention_hidden_size=10,
        drop_out=0.4,
        branch_drop_out=0.2,
        topk=0.05,
        v_vocab_size=1,
        j_vocab_size=1,
        fun_dim=64,
        vj_emb_dim=8,
        gate_hidden_dim=16,
        ablation_mode="seq_vj_fun"
    ):
        super(DeepLION2MV, self).__init__()

        self.tcr_num = tcr_num
        self.aa_num = aa_num
        self.feature_num = feature_num
        self.ablation_mode = ablation_mode

        if kernel_size is None:
            kernel_size = [2, 3, 4, 5, 6, 7]
        self.kernel_size = kernel_size

        if filter_num is None:
            filter_num = [3, 3, 3, 2, 2, 1]
        assert len(filter_num) == len(kernel_size)
        self.filter_num = filter_num
        self.all_filter_num = sum(self.filter_num)  # 14 in original DeepLION2

        self.attention_head_num = attention_head_num
        self.attention_hidden_size = attention_hidden_size
        self.attention_head_size = int(self.attention_hidden_size / self.attention_head_num)
        self.drop_out = drop_out
        self.branch_drop_out = branch_drop_out
        self.topk = max(1, int(self.tcr_num * topk))

        # -----------------------------------------------------------------
        # 1. Original DeepLION2 sequence encoder
        # -----------------------------------------------------------------
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=self.feature_num,
                    out_channels=self.filter_num[idx],
                    kernel_size=h,
                    stride=1
                ),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1)
            )
            for idx, h in enumerate(self.kernel_size)
        ])

        # -----------------------------------------------------------------
        # 2. Original DeepLION2 sparse self-attention backbone
        # -----------------------------------------------------------------
        self.query = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.key = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.value = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.attn_fc = nn.Linear(self.attention_hidden_size, self.all_filter_num)

        # Decision head (keep original style)
        self.mil_fc = nn.Linear(self.all_filter_num, 2)
        self.dropout = nn.Dropout(p=self.drop_out)

        # -----------------------------------------------------------------
        # 3. V/J adapter branch
        # -----------------------------------------------------------------
        self.v_embed = nn.Embedding(v_vocab_size, vj_emb_dim, padding_idx=0)
        self.j_embed = nn.Embedding(j_vocab_size, vj_emb_dim, padding_idx=0)

        self.vj_proj = nn.Sequential(
            nn.Linear(vj_emb_dim * 2, self.all_filter_num),
            nn.ReLU(),
            nn.Dropout(p=self.branch_drop_out)
        )

        self.vj_gate = nn.Sequential(
            nn.Linear(self.all_filter_num * 2 + 2, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, self.all_filter_num),
            nn.Sigmoid()
        )

        # -----------------------------------------------------------------
        # 4. Function adapter branch
        # -----------------------------------------------------------------
        self.fun_proj = nn.Sequential(
            nn.Linear(fun_dim, self.all_filter_num),
            nn.ReLU(),
            nn.Dropout(p=self.branch_drop_out)
        )

        self.fun_gate = nn.Sequential(
            nn.Linear(self.all_filter_num * 2 + 1, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, self.all_filter_num),
            nn.Sigmoid()
        )

        # -----------------------------------------------------------------
        # 5. Small learnable residual strength
        #    Use softplus(raw_alpha) to ensure positive small weights.
        #    softplus(-2.0) ~= 0.127
        # -----------------------------------------------------------------
        self.alpha_vj_raw = nn.Parameter(torch.tensor(-2.0))
        self.alpha_fun_raw = nn.Parameter(torch.tensor(-2.0))

        self._init_residual_branches()

    def _init_residual_branches(self):
        # Keep adapters conservative at the beginning.
        # The last gate bias is set negative so gate output is small initially.
        for layer in [self.vj_gate[-2], self.fun_gate[-2]]:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.weight)
                nn.init.constant_(layer.bias, -3.0)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.attention_head_num, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def encode_sequence(self, x):
        x = x.reshape(-1, self.feature_num, self.aa_num)
        out = [conv(x) for conv in self.convs]
        out = torch.cat(out, dim=1)
        out = out.reshape(-1, self.tcr_num, self.all_filter_num)
        return out

    def original_sequence_attention(self, seq_feat):
        # This part is kept aligned with the original DeepLION2 implementation.

        mixed_query_layer = self.query(seq_feat)
        mixed_key_layer = self.key(seq_feat)
        mixed_value_layer = self.value(seq_feat)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Complete self-attention (teacher-like target in original implementation)
        attention_scores_complete = torch.matmul(query_layer.detach(), key_layer.detach().transpose(-1, -2))
        attention_scores_complete = attention_scores_complete / math.sqrt(self.attention_head_size)
        attention_scores_complete = self.dropout(nn.Softmax(dim=-1)(attention_scores_complete))
        context_layer_complete = torch.matmul(attention_scores_complete, value_layer.detach())
        context_layer_complete = context_layer_complete.permute(0, 2, 1, 3).contiguous()
        new_context_layer_complete_shape = context_layer_complete.size()[:-2] + (self.attention_hidden_size,)
        context_layer_complete = context_layer_complete.view(*new_context_layer_complete_shape)
        context_layer_complete = self.attn_fc(context_layer_complete)

        # Sparse self-attention
        a_r = torch.matmul(query_layer.detach(), key_layer.detach().transpose(-1, -2))
        _, idx_r = torch.topk(torch.mean(a_r, 1), k=self.topk, dim=-1)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        idx_r = idx_r.unsqueeze(1).expand(-1, self.attention_head_num, -1, -1)
        value_layer_gather = torch.gather(
            value_layer.unsqueeze(3).expand(-1, -1, -1, self.tcr_num, -1),
            dim=3,
            index=idx_r.unsqueeze(-1).expand(-1, -1, -1, -1, self.attention_head_size)
        )
        attention_scores = torch.gather(attention_scores, dim=3, index=idx_r)

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)
        attention_probs_for_return = attention_probs

        attention_probs = attention_probs.unsqueeze(-2)
        context_layer = torch.matmul(attention_probs, value_layer_gather)
        context_layer = context_layer.flatten(-2, -1)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.attention_hidden_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        context_layer = self.attn_fc(context_layer)

        return context_layer, context_layer_complete, attention_probs_for_return

    def build_vj_residual(self, base_feat, v_idx, j_idx, vj_score):
        v_feat = self.v_embed(v_idx)
        j_feat = self.j_embed(j_idx)
        vj_feat = self.vj_proj(torch.cat([v_feat, j_feat], dim=-1))

        # Stabilize raw MiXCR scores
        vj_conf = torch.log1p(torch.clamp(vj_score, min=0.0))

        gate_in = torch.cat([base_feat.detach(), vj_feat, vj_conf], dim=-1)
        gate = self.vj_gate(gate_in)

        alpha_vj = F.softplus(self.alpha_vj_raw)
        res_vj = alpha_vj * gate * vj_feat
        return res_vj

    def build_fun_residual(self, base_feat, fun_feat, fun_conf):
        fun_feat = self.fun_proj(fun_feat)
        fun_conf = fun_conf.unsqueeze(-1)

        gate_in = torch.cat([base_feat.detach(), fun_feat, fun_conf], dim=-1)
        gate = self.fun_gate(gate_in)

        alpha_fun = F.softplus(self.alpha_fun_raw)
        res_fun = alpha_fun * gate * fun_feat
        return res_fun

    def fuse_views(self, seq_context, v_idx, j_idx, vj_score, fun_feat, fun_conf):
        # Conservative late residual fusion
        if self.ablation_mode == "seq":
            return seq_context

        elif self.ablation_mode == "seq_vj":
            res_vj = self.build_vj_residual(seq_context, v_idx, j_idx, vj_score)
            return seq_context + res_vj

        elif self.ablation_mode == "seq_fun":
            res_fun = self.build_fun_residual(seq_context, fun_feat, fun_conf)
            return seq_context + res_fun

        elif self.ablation_mode == "seq_vj_fun":
            res_vj = self.build_vj_residual(seq_context, v_idx, j_idx, vj_score)
            base = seq_context + res_vj
            res_fun = self.build_fun_residual(base, fun_feat, fun_conf)
            return base + res_fun

        else:
            raise ValueError("Unsupported ablation_mode: {0}".format(self.ablation_mode))

    def forward(self, seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf):
        # 1. Original sequence branch
        seq_feat = self.encode_sequence(seq_x)

        # 2. Original attention branch
        seq_context, seq_context_complete, attention_probs = self.original_sequence_attention(seq_feat)

        # 3. Conservative residual enhancement
        enhanced_context = self.fuse_views(seq_context, v_idx, j_idx, vj_score, fun_feat, fun_conf)

        # 4. Original decision style: mil_fc -> mean pooling -> dropout
        out = self.mil_fc(enhanced_context)
        out = torch.sum(out, dim=1) / self.tcr_num
        out = self.dropout(out)

        return out, attention_probs, seq_context, seq_context_complete

    @staticmethod
    def _build_tensor_inputs(sps, aa_f, tcr_num):
        aa_v = utils.get_features(aa_f)

        if len(sps) == 0:
            raise ValueError("No samples were loaded. Please check file naming and fold directories.")

        fun_dim = None
        for sp in sps:
            if len(sp) > 0:
                fun_dim = len(sp[0][7])
                break

        if fun_dim is None:
            raise ValueError("All loaded samples are empty after preprocessing.")

        seq_batch = np.zeros((len(sps), tcr_num, 15, 24), dtype=np.float32)
        v_batch = np.zeros((len(sps), tcr_num), dtype=np.int64)
        j_batch = np.zeros((len(sps), tcr_num), dtype=np.int64)
        vj_score_batch = np.zeros((len(sps), tcr_num, 2), dtype=np.float32)
        fun_batch = np.zeros((len(sps), tcr_num, fun_dim), dtype=np.float32)
        fun_conf_batch = np.zeros((len(sps), tcr_num), dtype=np.float32)

        for i, sp in enumerate(sps):
            for j, tcr in enumerate(sp[:tcr_num]):
                # tcr tuple:
                # [amino_acid, v_idx, frequency, target_seq, j_idx, v_score, j_score, fun_mu, fun_unc]
                seq = tcr[3] if tcr[3] else tcr[0]
                seq = seq + "X" * (24 - len(seq))
                seq = seq[:24]

                seq_mat = []
                for aa in seq:
                    seq_mat.append(aa_v[aa.upper()])
                seq_mat = np.array(seq_mat, dtype=np.float32).T

                seq_batch[i, j] = seq_mat
                v_batch[i, j] = int(tcr[1])
                j_batch[i, j] = int(tcr[4])
                vj_score_batch[i, j, 0] = float(tcr[5])
                vj_score_batch[i, j, 1] = float(tcr[6])
                fun_batch[i, j] = np.array(tcr[7], dtype=np.float32)

                unc = float(tcr[8])
                fun_conf_batch[i, j] = 1.0 / (1.0 + unc)

        return (
            torch.tensor(seq_batch, dtype=torch.float32),
            torch.tensor(v_batch, dtype=torch.long),
            torch.tensor(j_batch, dtype=torch.long),
            torch.tensor(vj_score_batch, dtype=torch.float32),
            torch.tensor(fun_batch, dtype=torch.float32),
            torch.tensor(fun_conf_batch, dtype=torch.float32),
            fun_dim
        )

    @staticmethod
    def _predict_with_model(
        model,
        sps,
        aa_f,
        tcr_num,
        device
    ):
        seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, fun_dim = DeepLION2MV._build_tensor_inputs(sps, aa_f, tcr_num)

        dataset = Data.TensorDataset(seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf)
        loader = Data.DataLoader(dataset, batch_size=1, shuffle=False)

        probs = []
        model.eval()
        with torch.no_grad():
            for batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf in loader:
                batch_seq = batch_seq.to(device)
                batch_v = batch_v.to(device)
                batch_j = batch_j.to(device)
                batch_vj_score = batch_vj_score.to(device)
                batch_fun = batch_fun.to(device)
                batch_fun_conf = batch_fun_conf.to(device)

                pred, _, _, _ = model(batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf)
                prob = float(1 / (1 + math.exp(-pred[0][1] + pred[0][0])))
                probs.append(prob)
        model.train()
        return probs

    @staticmethod
    def _compute_binary_metrics(probs, labels, thres=0.5):
        preds = [1 if p > thres else 0 for p in probs]

        acc = accuracy_score(labels, preds)
        sen = recall_score(labels, preds)

        y_labels_ = [1 - y for y in labels]
        y_pred_ = [1 - y for y in preds]
        spe = recall_score(y_labels_, y_pred_)

        mcc = matthews_corrcoef(labels, preds)

        try:
            auc = roc_auc_score(labels, probs)
        except Exception:
            auc = -1.0

        return {
            "acc": acc,
            "sen": sen,
            "spe": spe,
            "mcc": mcc,
            "auc": auc
        }

    @staticmethod
    def training(
        sps,
        lbs,
        tcr_num,
        lr,
        ep,
        dropout,
        log_inr,
        model_f,
        aa_f,
        device,
        v_vocab_size,
        j_vocab_size,
        valid_sps=None,
        valid_lbs=None,
        attention_head_num=1,
        attention_hidden_size=10,
        topk=0.05,
        ablation_mode="seq_vj_fun",
        save_by="auc",
        branch_dropout=0.2,
        shuffle=True
    ):
        seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, fun_dim = DeepLION2MV._build_tensor_inputs(sps, aa_f, tcr_num)
        label_batch = torch.LongTensor(lbs)

        dataset = Data.TensorDataset(seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, label_batch)
        loader = Data.DataLoader(dataset, len(seq_x), shuffle=shuffle)

        save_dir = os.path.dirname(model_f)
        if save_dir != "" and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        model = DeepLION2MV(
            tcr_num=tcr_num,
            attention_head_num=attention_head_num,
            attention_hidden_size=attention_hidden_size,
            topk=topk,
            drop_out=dropout,
            branch_drop_out=branch_dropout,
            v_vocab_size=v_vocab_size,
            j_vocab_size=j_vocab_size,
            fun_dim=fun_dim,
            ablation_mode=ablation_mode
        ).to(torch.device(device))

        optimizer = optim.Adam(model.parameters(), lr=lr)

        if os.path.exists(model_f):
            model_f = model_f + "_overlap.pth"

        criterion_1 = nn.CrossEntropyLoss().to(device)
        criterion_2 = nn.MSELoss().to(device)

        best_record = {
            "epoch": -1,
            "acc": -1.0,
            "sen": -1.0,
            "spe": -1.0,
            "mcc": -1.0,
            "auc": -1.0
        }

        for epoch in range(ep):
            epoch_loss = 0.0

            for batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf, batch_y in loader:
                batch_seq = batch_seq.to(device)
                batch_v = batch_v.to(device)
                batch_j = batch_j.to(device)
                batch_vj_score = batch_vj_score.to(device)
                batch_fun = batch_fun.to(device)
                batch_fun_conf = batch_fun_conf.to(device)
                batch_y = batch_y.to(device)

                pred, _, attn_out, attn_out_complete = model(
                    batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf
                )
                loss = criterion_1(pred, batch_y) + criterion_2(attn_out, attn_out_complete)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch + 1) % log_inr == 0:
                avg_loss = epoch_loss / len(loader)

                alpha_vj = float(F.softplus(model.alpha_vj_raw).detach().cpu().item())
                alpha_fun = float(F.softplus(model.alpha_fun_raw).detach().cpu().item())

                print(
                    "Epoch: {0:04d} | train_loss = {1:.6f} | alpha_vj = {2:.6f} | alpha_fun = {3:.6f}".format(
                        epoch + 1, avg_loss, alpha_vj, alpha_fun
                    )
                )

                if valid_sps and valid_lbs:
                    valid_probs = DeepLION2MV._predict_with_model(
                        model,
                        valid_sps,
                        aa_f,
                        tcr_num,
                        device
                    )

                    valid_metrics = DeepLION2MV._compute_binary_metrics(valid_probs, valid_lbs)

                    print(
                        "             valid_acc = {0:.6f} | valid_sen = {1:.6f} | valid_spe = {2:.6f} | valid_mcc = {3:.6f} | valid_auc = {4:.6f}".format(
                            valid_metrics["acc"],
                            valid_metrics["sen"],
                            valid_metrics["spe"],
                            valid_metrics["mcc"],
                            valid_metrics["auc"]
                        )
                    )

                    print(
                        "             best_epoch = {0} | best_acc = {1:.6f} | best_auc = {2:.6f}".format(
                            best_record["epoch"],
                            best_record["acc"],
                            best_record["auc"]
                        )
                    )

                    better = False
                    if save_by == "auc":
                        if valid_metrics["auc"] > best_record["auc"]:
                            better = True
                        elif valid_metrics["auc"] == best_record["auc"] and valid_metrics["acc"] > best_record["acc"]:
                            better = True
                    else:
                        if valid_metrics["acc"] > best_record["acc"]:
                            better = True
                        elif valid_metrics["acc"] == best_record["acc"] and valid_metrics["auc"] > best_record["auc"]:
                            better = True

                    if better:
                        best_record = {
                            "epoch": epoch + 1,
                            "acc": valid_metrics["acc"],
                            "sen": valid_metrics["sen"],
                            "spe": valid_metrics["spe"],
                            "mcc": valid_metrics["mcc"],
                            "auc": valid_metrics["auc"]
                        }
                        torch.save(model.state_dict(), model_f)
                        print("             >>> checkpoint updated and saved to: {0}".format(model_f))

        if not (valid_sps and valid_lbs):
            torch.save(model.state_dict(), model_f)
            print("The trained model has been saved to: " + model_f)
            return {
                "model_f": model_f,
                "epoch": ep,
                "acc": -1.0,
                "sen": -1.0,
                "spe": -1.0,
                "mcc": -1.0,
                "auc": -1.0
            }

        print(
            "Best validation checkpoint saved to: {0} | epoch = {1} | acc = {2:.6f} | auc = {3:.6f}".format(
                model_f,
                best_record["epoch"],
                best_record["acc"],
                best_record["auc"]
            )
        )

        best_record["model_f"] = model_f
        return best_record

    @staticmethod
    def prediction(
        sps,
        model_f,
        aa_f,
        tcr_num,
        device,
        v_vocab_size,
        j_vocab_size,
        attention_head_num=1,
        attention_hidden_size=10,
        topk=0.05,
        ablation_mode="seq_vj_fun",
        branch_dropout=0.2
    ):
        seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, fun_dim = DeepLION2MV._build_tensor_inputs(sps, aa_f, tcr_num)

        model = DeepLION2MV(
            tcr_num=tcr_num,
            attention_head_num=attention_head_num,
            attention_hidden_size=attention_hidden_size,
            topk=topk,
            v_vocab_size=v_vocab_size,
            j_vocab_size=j_vocab_size,
            fun_dim=fun_dim,
            ablation_mode=ablation_mode,
            branch_drop_out=branch_dropout
        ).to(device)

        model.load_state_dict(torch.load(model_f, map_location=device))
        model = model.eval()

        dataset = Data.TensorDataset(seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf)
        loader = Data.DataLoader(dataset, batch_size=1, shuffle=False)

        repertoire_scores = []
        with torch.no_grad():
            for batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf in loader:
                batch_seq = batch_seq.to(device)
                batch_v = batch_v.to(device)
                batch_j = batch_j.to(device)
                batch_vj_score = batch_vj_score.to(device)
                batch_fun = batch_fun.to(device)
                batch_fun_conf = batch_fun_conf.to(device)

                pred, _, _, _ = model(batch_seq, batch_v, batch_j, batch_vj_score, batch_fun, batch_fun_conf)
                prob = float(1 / (1 + math.exp(-pred[0][1] + pred[0][0])))
                repertoire_scores.append(prob)

        return repertoire_scores