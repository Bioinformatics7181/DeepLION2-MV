# -------------------------------------------------------------------------
# Name: network_mv.py
# Coding: utf8
# Intro: Multi-view DeepLION2 with ablation modes.
# -------------------------------------------------------------------------

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as Data
import torch.optim as optim
from sklearn.metrics import accuracy_score

import utils


class DeepLION2MV(nn.Module):
    """
    DeepLION2MV keeps the original DeepLION2 backbone and adds:
    - V/J branch
    - Function branch
    - Hierarchical gated fusion

    Supported ablation modes:
    - seq        : sequence only
    - seq_vj_fun : sequence + V/J + function
    - seq_vj     : sequence + V/J
    - seq_fun    : sequence + function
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
        topk=0.05,
        v_vocab_size=1,
        j_vocab_size=1,
        fun_dim=64,
        vj_emb_dim=8,
        gate_hidden_dim=32,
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
        self.all_filter_num = sum(self.filter_num)  # 14 in the original setting

        self.attention_head_num = attention_head_num
        self.attention_hidden_size = attention_hidden_size
        self.attention_head_size = int(self.attention_hidden_size / self.attention_head_num)
        self.drop_out = drop_out
        self.topk_ratio = topk
        self.topk = max(1, int(self.tcr_num * topk))

        # -------------------------
        # 1. Original sequence encoder
        # -------------------------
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

        # -------------------------
        # 2. V/J branch
        # -------------------------
        self.v_embed = nn.Embedding(v_vocab_size, vj_emb_dim, padding_idx=0)
        self.j_embed = nn.Embedding(j_vocab_size, vj_emb_dim, padding_idx=0)
        self.vj_proj = nn.Sequential(
            nn.Linear(vj_emb_dim * 2, self.all_filter_num),
            nn.ReLU(),
            nn.Dropout(p=self.drop_out)
        )

        # -------------------------
        # 3. Function branch
        # -------------------------
        self.fun_proj = nn.Sequential(
            nn.Linear(fun_dim, self.all_filter_num),
            nn.ReLU(),
            nn.Dropout(p=self.drop_out)
        )

        # -------------------------
        # 4. Gates
        # -------------------------
        self.id_gate = nn.Sequential(
            nn.Linear(self.all_filter_num * 2 + 2, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, self.all_filter_num),
            nn.Sigmoid()
        )

        self.fun_gate = nn.Sequential(
            nn.Linear(self.all_filter_num * 2 + 1, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, self.all_filter_num),
            nn.Sigmoid()
        )

        # -------------------------
        # 5. Original DeepLION2 sparse self-attention backbone
        # -------------------------
        self.query = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.key = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.value = nn.Linear(self.all_filter_num, self.attention_hidden_size)
        self.attn_fc = nn.Linear(self.attention_hidden_size, self.all_filter_num)

        self.mil_fc = nn.Linear(self.all_filter_num, 2)
        self.dropout = nn.Dropout(p=self.drop_out)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.attention_head_num, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def encode_sequence(self, x):
        # x: [B, N, 15, 24]
        x = x.reshape(-1, self.feature_num, self.aa_num)
        out = [conv(x) for conv in self.convs]
        out = torch.cat(out, dim=1)
        out = out.reshape(-1, self.tcr_num, self.all_filter_num)
        return out

    def fuse_seq_vj(self, seq_feat, v_idx, j_idx, vj_score):
        v_feat = self.v_embed(v_idx)
        j_feat = self.j_embed(j_idx)
        vj_feat = self.vj_proj(torch.cat([v_feat, j_feat], dim=-1))

        # Stabilize raw scores
        vj_conf = torch.log1p(torch.clamp(vj_score, min=0.0))

        gate_id_in = torch.cat([seq_feat, vj_feat, vj_conf], dim=-1)
        g_id = self.id_gate(gate_id_in)
        h_id = g_id * seq_feat + (1.0 - g_id) * vj_feat
        return h_id

    def fuse_seq_fun(self, base_feat, fun_feat, fun_conf):
        fun_feat = self.fun_proj(fun_feat)
        fun_conf = fun_conf.unsqueeze(-1)

        gate_fun_in = torch.cat([base_feat, fun_feat, fun_conf], dim=-1)
        g_fun = self.fun_gate(gate_fun_in)
        h_mv = g_fun * base_feat + (1.0 - g_fun) * fun_feat
        return h_mv

    def fuse_views(self, seq_feat, v_idx, j_idx, vj_score, fun_feat, fun_conf):
        if self.ablation_mode == "seq":
            return seq_feat

        elif self.ablation_mode == "seq_vj_fun":
            h_id = self.fuse_seq_vj(seq_feat, v_idx, j_idx, vj_score)
            h_mv = self.fuse_seq_fun(h_id, fun_feat, fun_conf)
            return h_mv

        elif self.ablation_mode == "seq_vj":
            h_id = self.fuse_seq_vj(seq_feat, v_idx, j_idx, vj_score)
            return h_id

        elif self.ablation_mode == "seq_fun":
            h_mv = self.fuse_seq_fun(seq_feat, fun_feat, fun_conf)
            return h_mv

        else:
            raise ValueError("Unsupported ablation_mode: {0}".format(self.ablation_mode))

    def forward(self, seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf):
        seq_feat = self.encode_sequence(seq_x)
        x = self.fuse_views(seq_feat, v_idx, j_idx, vj_score, fun_feat, fun_conf)

        # ----- Full attention -----
        query_complete = self.query(x)
        key_complete = self.key(x)
        value_complete = self.value(x)

        query_complete = self.transpose_for_scores(query_complete)
        key_complete = self.transpose_for_scores(key_complete)
        value_complete = self.transpose_for_scores(value_complete)

        attention_scores_complete = torch.matmul(query_complete, key_complete.transpose(-1, -2))
        attention_scores_complete = attention_scores_complete / math.sqrt(self.attention_head_size)
        attention_probs_complete = nn.Softmax(dim=-1)(attention_scores_complete)
        attention_probs_complete = self.dropout(attention_probs_complete)

        context_layer_complete = torch.matmul(attention_probs_complete, value_complete)
        context_layer_complete = context_layer_complete.permute(0, 2, 1, 3).contiguous()
        new_context_shape = context_layer_complete.size()[:-2] + (self.attention_hidden_size,)
        context_layer_complete = context_layer_complete.view(*new_context_shape)
        attn_out_complete = self.attn_fc(context_layer_complete)

        # ----- Sparse attention -----
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        query = self.transpose_for_scores(query)
        key = self.transpose_for_scores(key)
        value = self.transpose_for_scores(value)

        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        topk_idx = torch.topk(attention_scores, k=self.topk, dim=-1).indices
        sparse_mask = torch.full_like(attention_scores, fill_value=-1e9)
        sparse_mask.scatter_(-1, topk_idx, 0.0)
        attention_scores_sparse = attention_scores + sparse_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores_sparse)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_shape = context_layer.size()[:-2] + (self.attention_hidden_size,)
        context_layer = context_layer.view(*new_context_shape)
        attn_out = self.attn_fc(context_layer)

        # ----- Original decision logic -----
        tcr_logits = self.dropout(self.mil_fc(attn_out))   # [B, N, 2]
        pred = torch.mean(tcr_logits, dim=1)               # [B, 2]

        return pred, attention_probs, attn_out, attn_out_complete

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
        shuffle=True
    ):
        seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, fun_dim = DeepLION2MV._build_tensor_inputs(sps, aa_f, tcr_num)
        label_batch = torch.LongTensor(lbs)

        dataset = Data.TensorDataset(seq_x, v_idx, j_idx, vj_score, fun_feat, fun_conf, label_batch)
        loader = Data.DataLoader(dataset, len(seq_x), shuffle=shuffle)

        # Ensure save directory exists
        save_dir = os.path.dirname(model_f)
        if save_dir != "" and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        model = DeepLION2MV(
            tcr_num=tcr_num,
            drop_out=dropout,
            attention_head_num=attention_head_num,
            attention_hidden_size=attention_hidden_size,
            topk=topk,
            v_vocab_size=v_vocab_size,
            j_vocab_size=j_vocab_size,
            fun_dim=fun_dim,
            ablation_mode=ablation_mode
        ).to(torch.device(device))

        optimizer = optim.Adam(model.parameters(), lr=lr)

        if os.path.exists(model_f):
            model_f = model_f + "_overlap.pth"

        max_acc = 0
        valid_model_f = model_f + "_temp.pth"
        criterion_1 = nn.CrossEntropyLoss().to(device)
        criterion_2 = nn.MSELoss().to(device)

        for epoch in range(ep):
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

                if (epoch + 1) % log_inr == 0:
                    print("Epoch:", "%04d" % (epoch + 1), "loss =", "{:.6f}".format(loss))
                    if valid_sps and valid_lbs:
                        torch.save(model.state_dict(), valid_model_f)
                        valid_probs = DeepLION2MV.prediction(
                            valid_sps,
                            valid_model_f,
                            aa_f,
                            tcr_num,
                            device,
                            v_vocab_size=v_vocab_size,
                            j_vocab_size=j_vocab_size,
                            attention_head_num=attention_head_num,
                            attention_hidden_size=attention_hidden_size,
                            topk=topk,
                            ablation_mode=ablation_mode
                        )
                        valid_preds = [1 if pred > 0.5 else 0 for pred in valid_probs]
                        valid_acc = accuracy_score(valid_lbs, valid_preds)
                        if valid_acc > max_acc:
                            max_acc = valid_acc
                            if os.path.exists(model_f):
                                os.remove(model_f)
                            os.rename(valid_model_f, model_f)
                        else:
                            if os.path.exists(valid_model_f):
                                os.remove(valid_model_f)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if not (valid_sps and valid_lbs):
            torch.save(model.state_dict(), model_f)

        print("The trained model has been saved to: " + model_f)
        return 0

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
        ablation_mode="seq_vj_fun"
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
            ablation_mode=ablation_mode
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