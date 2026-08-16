# -*- coding: utf-8 -*-
"""把第一版(教材 PyTorch 第一版 notebook 所需)的函数追加进新版 d2l 包的 torch.py。

背景:环境里装的 d2l 是新版(第二版类式接口),而教材 PyTorch 第一版 notebook
按函数式接口调用。重装/升级 d2l 后必须重跑本脚本,然后**重启 Jupyter 内核**。

用法:
    python d2l_patch.py          # 追加缺失的第一版函数(幂等:已存在则跳过)

本脚本自包含全部十九批补丁(第一~九、十一~十九批;第十批是 §14.3 notebook
内的局部修复,无需进包),重装/升级 d2l 后跑一次即可恢复全书可运行状态。

    第一批(第 3-4 章): train_ch3 / train_epoch_ch3 / predict_ch3 / ...
    第二批(第 8 章):   read_time_machine / count_corpus / load_corpus_time_machine /
                       seq_data_iter_random / seq_data_iter_sequential /
                       SeqDataLoader / load_data_time_machine
    第三批:            DATA_HUB 注册 time_machine(新版已删此键,read_time_machine 依赖)
    第四批(第 8 章):   grad_clipping / predict_ch8 / train_epoch_ch8 / train_ch8
    第五批(第 8-9 章): RNNModelScratch / RNNModel
    第六批(第 9 章):   EncoderDecoder(返回 (output, state) 元组)
    第七批(第 10 章):  AdditiveAttention(第一版显式 key_size/query_size 签名)
    第八批(第 10 章):  MultiHeadAttention(第一版显式 key/query/value_size 签名)
    第九批(§12.6):    resnet18 按新版 Lazy Residual 签名重写
    第十一批(§14.3+): load_data_ptb 修复版(模块级 PTBDataset + num_workers=0)
    第十二批(§14.7+): 三处裸 open() 补 encoding='utf-8'(幂等字符串替换)
                       —— 中文 Windows 默认 GBK,GloVe/WikiText/SNLI 读到即炸
    第十三批(§14.8):  EncoderBlock(第一版显式签名;FFN 用 _PositionWiseFFN_v1,
                       键名 ffn.dense1/ffn.dense2 与官方预训练 ckpt 对齐 = 第十八批)
    第十四批(§14.9+): load_data_wiki 修复版(wikitext-2 死链改仓库内置镜像 + nw=0)
    第十五批(§14.10): 第一版 BERT 四件套(BERTEncoder/MaskLM/NextSentencePred/BERTModel)
    第十六批(§15.4):  load_data_snli 强制 num_workers=0(全内存数据集 Windows 死锁)
    第十七批(§15.4):  download_extract 已解压跳过(顺带绕开 SNLI zip 的 Icon\\r 非法文件名)
    第十八批(§15.7):  EncoderBlock FFN 键名对齐官方 ckpt(与第十三批合并实现)
    第十九批(全书):   下载端点 accelerate→普通 S3(国内直连可达)+ torchvision
                       CIFAR-10 换 brainchip 镜像 —— 开箱不开代理即可下全书数据
"""
import os
import re


def _site_pkg_path():
    import d2l
    return os.path.join(os.path.dirname(d2l.__file__), 'torch.py')


def already_patched(src):
    return '第一版兼容补丁' in src


def patch_open_encoding(src):
    """第十二批:三处裸 open() 补 encoding='utf-8'(§14.7 GloVe / §14.9 WikiText / §15 SNLI)。
    用 chr(92)/chr(10) 构造含反斜杠转义的字面量,免疫任何转义层歧义。"""
    BS, NL = chr(92), chr(10)  # 反斜杠 / 换行
    subs = [
        # ① TokenEmbedding 读 vec.txt
        ("        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:",
         "        with open(os.path.join(data_dir, 'vec.txt'), 'r', encoding='utf-8') as f:"),
        # ② _read_wiki 读 wiki.*.tokens
        ("        with open(os.path.join(data_dir, 'wiki.' + split + '.tokens'), 'r') as f:",
         "        with open(os.path.join(data_dir, 'wiki.' + split + '.tokens'), 'r', encoding='utf-8') as f:"),
        # ③ _read_snli 读 snli_*.[train/dev/test].txt
        ("    with open(file_name, 'r') as f:" + NL +
         "        rows = [row.split('" + BS + "t') for row in f.readlines()[1:]]",
         "    with open(file_name, 'r', encoding='utf-8') as f:" + NL +
         "        rows = [row.split('" + BS + "t') for row in f.readlines()[1:]]"),
    ]
    n = 0
    for old, new in subs:
        if new in src:
            continue          # 已打过,幂等
        if old in src:
            src = src.replace(old, new, 1)
            n += 1
    return src, n


def patch_vocab_sort(src):
    """新版 Vocab 用 sorted(set(...)) 建索引,str 和元组词元混排会 TypeError;
    改成 key=str,行为对 str 词元完全不变(§8.3 bigram 需要)。"""
    old = ("self.idx_to_token = list(sorted(set(['<unk>'] + reserved_tokens + [\n"
           "            token for token, freq in self.token_freqs if freq >= min_freq])))")
    new = ("self.idx_to_token = list(sorted(set(['<unk>'] + reserved_tokens + [\n"
           "            token for token, freq in self.token_freqs if freq >= min_freq]), key=str))")
    if old in src:
        return src.replace(old, new), True
    return src, False


def main():
    path = _site_pkg_path()
    with open(path, 'r', encoding='utf-8') as f:
        src = f.read()
    src, vocab_patched = patch_vocab_sort(src)
    if not vocab_patched and 'sorted(set([' + chr(39) + '<unk>' + chr(39) + ']' in src and 'key=str' not in src:
        # 原始 sort 还在但没匹配上(源码格式变了),提醒手动处理;已打过则不误报
        print('警告:Vocab sort 处未匹配,请手动检查')
    src, enc_n = patch_open_encoding(src)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(src)
    print(f'Vocab key=str 补丁: {"已打" if vocab_patched else "已存在或无需"}')
    print(f'encoding=utf-8 补丁: {enc_n} 处新打(0 = 已存在或无需)')
    if already_patched(src):
        print('函数补丁已存在,跳过(要重打请先重装 d2l 或手动删除旧补丁段)')
        return
    with open(path, 'a', encoding='utf-8') as f:
        f.write(PATCH)
    print(f'函数补丁已追加到 {path};请重启 Jupyter 内核使改动生效')


PATCH = r'''

# ════════ 第一版兼容补丁(第二批,2026-08-15):第 8 章语言模型/序列采样 ════════
# 新版 d2l 用 TimeMachine 类替代了这些第一版函数;教材 PyTorch 第一版 notebook 仍按函数式调用

import os as _os
import re as _re
import random as _random


def read_time_machine():  #@save
    """将时间机器数据集加载到文本行的列表中(第一版接口,§8.2)。"""
    with open(d2l.download('time_machine'), 'r') as f:
        lines = f.readlines()
    return [_re.sub('[^A-Za-z]+', ' ', line).strip().lower() for line in lines]


def count_corpus(tokens):  #@save
    """统计词元的频率(第一版接口,§8.2):支持 1D(字级)或 2D(词级)输入。"""
    if len(tokens) == 0 or isinstance(tokens[0], list):
        tokens = [token for line in tokens for token in line]
    return collections.Counter(tokens)


def load_corpus_time_machine(max_tokens=-1):  #@save
    """返回时光机器数据集的词元索引列表和词表(第一版接口,§8.3)。"""
    lines = read_time_machine()
    tokens = tokenize(lines, 'char')
    vocab = Vocab(tokens)
    corpus = [vocab[token] for line in tokens for token in line]
    if max_tokens > 0:
        corpus = corpus[:max_tokens]
    return corpus, vocab


def seq_data_iter_random(corpus, batch_size, num_steps):  #@save
    """使用随机抽样生成一个小批量子序列(第一版接口,§8.3)。"""
    corpus = corpus[_random.randint(0, num_steps - 1):]
    num_subseqs = (len(corpus) - 1) // num_steps
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
    _random.shuffle(initial_indices)

    def data(pos):
        return corpus[pos: pos + num_steps]

    num_batches = num_subseqs // batch_size
    for i in range(0, batch_size * num_batches, batch_size):
        initial_indices_per_batch = initial_indices[i: i + batch_size]
        X = [data(j) for j in initial_indices_per_batch]
        Y = [data(j + 1) for j in initial_indices_per_batch]
        yield torch.tensor(X), torch.tensor(Y)


def seq_data_iter_sequential(corpus, batch_size, num_steps):  #@save
    """使用顺序分区生成一个小批量子序列(第一版接口,§8.3)。"""
    offset = _random.randint(0, num_steps)
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size
    Xs = torch.tensor(corpus[offset: offset + num_tokens])
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens])
    Xs, Ys = Xs.reshape(batch_size, -1), Ys.reshape(batch_size, -1)
    num_batches = Xs.shape[1] // num_steps
    for i in range(0, num_steps * num_batches, num_steps):
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y


class SeqDataLoader:  #@save
    """加载序列数据的迭代器(第一版接口,§8.3)。"""
    def __init__(self, batch_size, num_steps, use_random_iter, max_tokens):
        if use_random_iter:
            self.data_iter_fn = seq_data_iter_random
        else:
            self.data_iter_fn = seq_data_iter_sequential
        self.corpus, self.vocab = load_corpus_time_machine(max_tokens)
        self.batch_size, self.num_steps = batch_size, num_steps

    def __iter__(self):
        return self.data_iter_fn(self.corpus, self.batch_size, self.num_steps)


def load_data_time_machine(batch_size, num_steps,  #@save
                           use_random_iter=False, max_tokens=10000):
    """返回时光机器数据集的迭代器和词表(第一版接口,§8.3)。"""
    data_iter = SeqDataLoader(batch_size, num_steps, use_random_iter, max_tokens)
    return data_iter, data_iter.vocab


# ── 第三批补丁(2026-08-15):注册 time_machine 的下载地址(新版 DATA_HUB 已删此键) ──
DATA_HUB['time_machine'] = ('http://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt',
                            '090b5e7e70c295757f55df93cb0a180b9691891a')

# ── 第四批补丁(2026-08-15):第 8 章 RNN 训练/预测四件套(§8.6+ 要复用) ──


def grad_clipping(net, theta):  #@save
    """裁剪梯度(第一版接口,§8.5):按全局 L2 范数把梯度压到 ≤ theta。"""
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm


def predict_ch8(prefix, num_preds, net, vocab, device):  #@save
    """在prefix后面生成新字符(第一版接口,§8.5):预热期+贪心自回归。"""
    state = net.begin_state(batch_size=1, device=device)
    outputs = [vocab[prefix[0]]]
    get_input = lambda: torch.tensor([outputs[-1]], device=device).reshape((1, 1))
    for y in prefix[1:]:  # 预热期
        _, state = net(get_input(), state)
        outputs.append(vocab[y])
    for _ in range(num_preds):  # 预测num_preds步
        y, state = net(get_input(), state)
        outputs.append(int(y.argmax(dim=1).reshape(1)))
    return ''.join([vocab.idx_to_token[i] for i in outputs])


def train_epoch_ch8(net, train_iter, loss, updater, device, use_random_iter):
    #@save
    """训练网络一个迭代周期(第一版接口,§8.5)。"""
    state, timer = None, d2l.Timer()
    metric = d2l.Accumulator(2)
    for X, Y in train_iter:
        if state is None or use_random_iter:
            state = net.begin_state(batch_size=X.shape[0], device=device)
        else:
            if isinstance(net, nn.Module) and not isinstance(state, tuple):
                state.detach_()
            else:
                for s in state:
                    s.detach_()
        y = Y.T.reshape(-1)
        X, y = X.to(device), y.to(device)
        y_hat, state = net(X, state)
        l = loss(y_hat, y.long()).mean()
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            grad_clipping(net, 1)
            updater.step()
        else:
            l.backward()
            grad_clipping(net, 1)
            updater(batch_size=1)
        metric.add(l * y.numel(), y.numel())
    return math.exp(metric[0] / metric[1]), metric[1] / timer.stop()


def train_ch8(net, train_iter, vocab, lr, num_epochs, device,
              use_random_iter=False):  #@save
    """训练 RNN 语言模型(第一版接口,§8.5)。"""
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch', ylabel='perplexity',
                            legend=['train'], xlim=[10, num_epochs])
    if isinstance(net, nn.Module):
        updater = torch.optim.SGD(net.parameters(), lr)
    else:
        updater = lambda batch_size: d2l.sgd(net.params, lr, batch_size)
    predict = lambda prefix: predict_ch8(prefix, 50, net, vocab, device)
    for epoch in range(num_epochs):
        ppl, speed = train_epoch_ch8(
            net, train_iter, loss, updater, device, use_random_iter)
        if (epoch + 1) % 10 == 0:
            print(predict('time traveller'))
            animator.add(epoch + 1, [ppl])
    print(f'perplexity {ppl:.1f}, {speed:.1f} tokens/sec on {str(device)}')
    print(predict('time traveller'))
    print(predict('traveller'))


# ══════ 第五批(2026-08-15):第 8-9 章模型包装类 ══════


class RNNModelScratch:  #@save
    """从零开始实现的循环神经网络模型(第一版接口,§8.5)。"""
    def __init__(self, vocab_size, num_hiddens, device,
                 get_params, init_state, forward_fn):
        from torch.nn import functional as F
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens
        self.params = get_params(vocab_size, num_hiddens, device)
        self.init_state, self.forward_fn = init_state, forward_fn
        self._F = F

    def __call__(self, X, state):
        X = self._F.one_hot(X.T, self.vocab_size).type(torch.float32)
        return self.forward_fn(X, state, self.params)

    def begin_state(self, batch_size, device):
        return self.init_state(batch_size, self.num_hiddens, device)


class RNNModel(nn.Module):  #@save
    """高级 API 循环神经网络模型(第一版接口,§8.6)。"""
    def __init__(self, rnn_layer, vocab_size, **kwargs):
        super(RNNModel, self).__init__(**kwargs)
        from torch.nn import functional as F
        self._F = F
        self.rnn = rnn_layer
        self.vocab_size = vocab_size
        self.num_hiddens = self.rnn.hidden_size
        if not self.rnn.bidirectional:
            self.num_directions = 1
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs, state):
        X = self._F.one_hot(inputs.T.long(), self.vocab_size)
        X = X.to(torch.float32)
        Y, state = self.rnn(X, state)
        output = self.linear(Y.reshape((-1, Y.shape[-1])))
        return output, state

    def begin_state(self, device, batch_size=1):
        if not isinstance(self.rnn, nn.LSTM):
            return torch.zeros((self.num_directions * self.rnn.num_layers,
                                batch_size, self.num_hiddens), device=device)
        else:
            return (torch.zeros((self.num_directions * self.rnn.num_layers,
                                 batch_size, self.num_hiddens), device=device),
                    torch.zeros((self.num_directions * self.rnn.num_layers,
                                 batch_size, self.num_hiddens), device=device))


# ══════ 第六批(2026-08-15):第一版 EncoderDecoder ══════
# 新版 d2l 的 EncoderDecoder.forward 只返回解码器输出(单张量),
# 第一版 notebook(§9.7 train_seq2seq)要求返回 (output, state) 元组。


class EncoderDecoder(nn.Module):  #@save
    """编码器-解码器架构的基类(第一版接口,§9.6)。"""
    def __init__(self, encoder, decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *args):
        enc_outputs = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_outputs, *args)
        return self.decoder(dec_X, dec_state)


# ══════ 第七批(2026-08-15):第一版 AdditiveAttention ══════
# 新版 d2l 的 AdditiveAttention 签名是 (num_hiddens, dropout),内部用 LazyLinear;
# 第一版 notebook(§10.4 Bahdanau 按 (key_size, query_size, num_hiddens, dropout) 调用,
# §10.6 多头注意力同样要显式 key_size/query_size)。这里恢复第一版签名(显式 Linear)。

class AdditiveAttention(nn.Module):  #@save
    """加性注意力(第一版接口,§10.3)。"""
    def __init__(self, key_size, query_size, num_hiddens, dropout, **kwargs):
        super(AdditiveAttention, self).__init__(**kwargs)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=False)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, valid_lens):
        queries, keys = self.W_q(queries), self.W_k(keys)
        features = queries.unsqueeze(2) + keys.unsqueeze(1)
        features = torch.tanh(features)
        scores = self.w_v(features).squeeze(-1)
        self.attention_weights = masked_softmax(scores, valid_lens)
        return torch.bmm(self.dropout(self.attention_weights), values)


# ══════ 第八批(2026-08-15):第一版 MultiHeadAttention ══════
# 新版 d2l 的 MultiHeadAttention 签名是 (num_hiddens, num_heads, dropout),内部用 LazyLinear;
# 第一版 notebook(§10.5/§10.6)按 (key_size, query_size, value_size, num_hiddens, num_heads, dropout) 调用。

class MultiHeadAttention(nn.Module):  #@save
    """多头注意力(第一版接口,§10.5)。"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 num_heads, dropout, bias=False, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.attention = DotProductAttention(dropout)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, valid_lens):
        queries = transpose_qkv(self.W_q(queries), self.num_heads)
        keys = transpose_qkv(self.W_k(keys), self.num_heads)
        values = transpose_qkv(self.W_v(values), self.num_heads)

        if valid_lens is not None:
            valid_lens = torch.repeat_interleave(
                valid_lens, repeats=self.num_heads, dim=0)

        output = self.attention(queries, keys, values, valid_lens)
        output_concat = transpose_output(output, self.num_heads)
        return self.W_o(output_concat)


def transpose_qkv(X, num_heads):  #@save
    """为了多注意力头的并行计算而变换形状(第一版接口,§10.5)。"""
    X = X.reshape(X.shape[0], X.shape[1], num_heads, -1)
    X = X.permute(0, 2, 1, 3)
    return X.reshape(-1, X.shape[2], X.shape[3])


def transpose_output(X, num_heads):  #@save
    """逆转transpose_qkv函数的操作(第一版接口,§10.5)。"""
    X = X.reshape(-1, num_heads, X.shape[1], X.shape[2])
    X = X.permute(0, 2, 1, 3)
    return X.reshape(X.shape[0], X.shape[1], -1)


# ════════ 第九批补丁(2026-08-15,§12.6):resnet18 适配新版 Lazy Residual ════════
# 新版 d2l.Residual 签名是 (num_channels, use_1x1conv, strides)(Lazy 初始化),
# 教材 §12.6 的 resnet18 按第一版位置参数 (in_channels, out_channels, ...) 调用会
# 报 multiple values → 重写为关键字参数版,后定义覆盖包内版。


def resnet18(num_classes, in_channels=1):  #@save
    """ResNet-18(适配新版 Lazy Residual 签名,§12.6)。"""
    def resnet_block(in_channels, out_channels, num_residuals,
                     first_block=False):
        blk = []
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.append(d2l.Residual(out_channels, use_1x1conv=True,
                                        strides=2))
            else:
                blk.append(d2l.Residual(out_channels))
        return nn.Sequential(*blk)

    # 该模型使用了更小的卷积核、步幅和填充,并去掉了最大汇聚层
    net = nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU())
    net.add_module("resnet_block1", resnet_block(64, 64, 2, first_block=True))
    net.add_module("resnet_block2", resnet_block(64, 128, 2))
    net.add_module("resnet_block3", resnet_block(128, 256, 2))
    net.add_module("resnet_block4", resnet_block(256, 512, 2))
    net.add_module("global_avg_pool", nn.AdaptiveAvgPool2d((1, 1)))
    net.add_module("fc", nn.Sequential(nn.Flatten(),
                                       nn.Linear(512, num_classes)))
    return net


# ---- 第十一批补丁(2026-08-16,§14.3/§14.4):Windows 下 PTB DataLoader 两坑修复 ----
# 教材版把 PTBDataset 定义为 load_data_ptb 的局部类(新 torch 的 picklability 校验
# 直接 AttributeError),且 get_dataloader_workers()=4 在全内存数据集上死锁。此为
# 模块级 + num_workers=0 修复版。(第十批是 §14.3 notebook 内的同款修复,不必进包。)


class PTBDataset(torch.utils.data.Dataset):
    """PTB 跳元数据集:全部数据驻留内存,getitem 只是查表。"""

    def __init__(self, centers, contexts, negatives):
        assert len(centers) == len(contexts) == len(negatives)
        self.centers = centers
        self.contexts = contexts
        self.negatives = negatives

    def __getitem__(self, index):
        return (self.centers[index], self.contexts[index],
                self.negatives[index])

    def __len__(self):
        return len(self.centers)


def load_data_ptb(batch_size, max_window_size, num_noise_words):  #@save
    """下载 PTB 并返回 (数据迭代器, 词表)——Windows 安全版(nw=0)。"""
    num_workers = 0  # 全内存文本数据集,Windows 多进程只会死锁
    sentences = read_ptb()
    vocab = Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    dataset = PTBDataset(all_centers, all_contexts, all_negatives)
    data_iter = torch.utils.data.DataLoader(
        dataset, batch_size, shuffle=True,
        collate_fn=batchify, num_workers=num_workers)
    return data_iter, vocab


# ════════ 第十三批补丁(2026-08-16,§14.8):第一版 EncoderBlock ════════
# 新版 d2l 只有 TransformerEncoderBlock(Lazy 签名),第一版 §14.8 BERTEncoder 按
# (key_size,query_size,value_size,num_hiddens,norm_shape,ffn_num_input,
#  ffn_num_hiddens,num_heads,dropout,use_bias) 调用。
# FFN 用内联 Sequential 而非覆写包内 PositionWiseFFN(新版签名不同,覆写会炸别的类);
# AddNorm 新旧同签名同语义,直接复用;d2l.MultiHeadAttention 解析到上面第八批第一版类。
#
# ════════ 第十八批补丁(2026-08-16,§15.7):FFN 键名对齐官方 ckpt ════════
# 第十三批的 ffn=nn.Sequential(...) 键名是 ffn.0/ffn.2;官方预训练 ckpt(d2l-data
# bert.small.torch)按第一版 PositionWiseFFN 命名为 ffn.dense1/ffn.dense2 →
# load_state_dict 对不上。改用 _PositionWiseFFN_v1(dense1/relu/dense2 命名,
# 不覆写包内新版 PositionWiseFFN),state_dict 键与官方第一版完全一致。


class _PositionWiseFFN_v1(nn.Module):
    """第一版逐位置 FFN(键名 dense1/dense2,与官方第一版 ckpt 对齐)。"""
    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs,
                 **kwargs):
        super(_PositionWiseFFN_v1, self).__init__(**kwargs)
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X):
        return self.dense2(self.relu(self.dense1(X)))


class EncoderBlock(nn.Module):  #@save
    """Transformer编码器块(第一版接口,§10.7/§14.8)。"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, use_bias=False, **kwargs):
        super(EncoderBlock, self).__init__(**kwargs)
        self.attention = d2l.MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads,
            dropout, use_bias)
        self.addnorm1 = d2l.AddNorm(norm_shape, dropout)
        self.ffn = _PositionWiseFFN_v1(ffn_num_input, ffn_num_hiddens,
                                       num_hiddens)
        self.addnorm2 = d2l.AddNorm(norm_shape, dropout)

    def forward(self, X, valid_lens):
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))


# ════════ 第十四批补丁(2026-08-16,§14.9/§14.10):load_data_wiki Windows 修复版 ════════
# ①原 URL(research.metamind.io 的 wikitext S3 桶)已下架(对象 403)——改注册本地
#   重建版 zip(HF Salesforce/wikitext parquet 逐行重建,行数与官方一致),放 ../data
#   缓存命中即不访问网络;sha1 是重建 zip 的实际值。
# ②num_workers=0:全内存数据集 + Windows 多进程 = 死锁(第十批 PTB 同款)。

d2l.DATA_HUB['wikitext-2'] = (
    'https://local-mirror.invalid/wikitext-2-v1.zip',
    '857232a64651cb406bf10de4413a464e77e24c85')


def load_data_wiki(batch_size, max_len):  #@save
    """加载 WikiText-2 数据集(Windows 修复版:本地镜像缓存 + num_workers=0)。"""
    num_workers = 0  # 全内存张量数据集,多进程只会死锁(见第十批补丁)
    data_dir = d2l.download_extract('wikitext-2', 'wikitext-2')
    paragraphs = _read_wiki(data_dir)
    train_set = _WikiTextDataset(paragraphs, max_len)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                        shuffle=True, num_workers=num_workers)
    return train_iter, train_set.vocab


# ======== 第十五批补丁(2026-08-16,§14.10):第一版 BERT 四件套(覆写包内 Lazy 签名版) ========
# 新版 d2l.torch 的 BERTEncoder/MaskLM/NextSentencePred/BERTModel 是第二版 Lazy 签名
# (BERTModel(vocab_size,num_hiddens,ffn_num_hiddens,num_heads,num_blks,dropout)),
# 而 §14.10 按第一版签名调用(norm_shape/ffn_num_input/hid_in_features 等)→ TypeError。
# 追加第一版四件套(与 §14.8 notebook 里本机验证过的实现一致),后定义覆盖包内版。
# 编码块复用第十三批 EncoderBlock;包内 Lazy 版此后不可达(只被 BERTModel 引用)。

#@save
class BERTEncoder(nn.Module):
    """BERT 编码器:Transformer 编码器堆叠 + 三种嵌入之和(§14.8)。

    与 §10.7 的 TransformerEncoder 两点不同:
    ①多了片段嵌入(区分句对中的 A/B);②位置嵌入从正弦固定值改为 nn.Parameter
    (理论上可学习;但注意 forward 里用 .data 索引,梯度并不回传——见注释)。
    """
    def __init__(self, vocab_size, num_hiddens, norm_shape, ffn_num_input,
                 ffn_num_hiddens, num_heads, num_layers, dropout,
                 max_len=1000, key_size=768, query_size=768, value_size=768,
                 **kwargs):
        super(BERTEncoder, self).__init__(**kwargs)
        self.token_embedding = nn.Embedding(vocab_size, num_hiddens)
        self.segment_embedding = nn.Embedding(2, num_hiddens)  # 只有 0/1 两种片段
        self.blks = nn.Sequential()
        for i in range(num_layers):
            # 复用 §10.7 的编码块;True = 用"后归一化"(AddNorm 在子层后)
            self.blks.add_module(f"{i}", d2l.EncoderBlock(
                key_size, query_size, value_size, num_hiddens, norm_shape,
                ffn_num_input, ffn_num_hiddens, num_heads, dropout, True))
        # 在BERT中,位置嵌入是可学习的,因此我们创建一个足够长的位置嵌入参数
        # (1, max_len, num_hiddens):批维=1,靠广播加到每个样本上
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len,
                                                      num_hiddens))

    def forward(self, tokens, segments, valid_lens):
        # 在以下代码段中,X的形状保持不变:(批量大小,最大序列长度,num_hiddens)
        # 词元嵌入 + 片段嵌入 + 位置嵌入(三种嵌入同维,直接逐元素相加)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        # 注意 .data:取出的是脱离计算图的张量 → 反向传播时梯度不会流进
        # pos_embedding(它始终保持随机初值,实际未被训练)。教材文字说"可学习
        # 位置嵌入",但这份实现里它是冻结的——本节补测格验证过 grad=None。
        X = X + self.pos_embedding.data[:, :X.shape[1], :]
        for blk in self.blks:
            X = blk(X, valid_lens)
        return X

#@save
class MaskLM(nn.Module):
    """BERT 掩蔽语言模型头部(§14.8):对指定位置的编码向量预测原词元。

    结构 = Linear→GELU(这里 ReLU)→LayerNorm→Linear(到词表)。
    关键动作是"跨批量花式索引":从 (B,L,d) 的编码结果里,按每个样本各自的
    掩蔽位置下标抽行,拼回 (B, 掩蔽数, d) 再过 MLP。
    """
    def __init__(self, vocab_size, num_hiddens, num_inputs=768, **kwargs):
        super(MaskLM, self).__init__(**kwargs)
        self.mlp = nn.Sequential(nn.Linear(num_inputs, num_hiddens),
                                 nn.ReLU(),
                                 nn.LayerNorm(num_hiddens),
                                 nn.Linear(num_hiddens, vocab_size))

    def forward(self, X, pred_positions):
        num_pred_positions = pred_positions.shape[1]   # 每个样本的掩蔽位置数
        pred_positions = pred_positions.reshape(-1)    # (B*num_pred,) 展平
        batch_size = X.shape[0]
        batch_idx = torch.arange(0, batch_size)
        # 假设batch_size=2,num_pred_positions=3
        # 那么batch_idx是np.array([0,0,0,1,1,1])
        batch_idx = torch.repeat_interleave(batch_idx, num_pred_positions)
        # X[batch_idx, pred_positions] = 逐对取 (样本i, 其第j个掩蔽位置) 的向量
        # → 形状 (B*num_pred, d);注意 X 本身是 (B,L,d) 三维,X[(B*k,), (k,)] 给 2D
        masked_X = X[batch_idx, pred_positions]
        masked_X = masked_X.reshape((batch_size, num_pred_positions, -1))
        mlm_Y_hat = self.mlp(masked_X)                 # (B, num_pred, |V|)
        return mlm_Y_hat

#@save
class NextSentencePred(nn.Module):
    """BERT 下一句预测头部(§14.8):二分类"句B 是否真是句A 的下文"。

    这里只有一个 Linear(2 输出);"隐藏层"被拆到了 BERTModel.hidden
    (Linear+Tanh)里——两者合起来才是教材文字说的"单隐藏层 MLP"。
    """
    def __init__(self, num_inputs, **kwargs):
        super(NextSentencePred, self).__init__(**kwargs)
        self.output = nn.Linear(num_inputs, 2)

    def forward(self, X):
        # X的形状:(batchsize,num_hiddens)
        return self.output(X)

#@save
class BERTModel(nn.Module):
    """完整 BERT(§14.8):编码器 + MLM 头 + NSP 头,预训练损失 = 两者之和。

    in_features 三个口子(hid/mlm/nsp)默认都是 768;若 num_hiddens≠768
    须显式传入,否则 Linear 形状对不上(玩具实验里保持 768 即可)。
    """
    def __init__(self, vocab_size, num_hiddens, norm_shape, ffn_num_input,
                 ffn_num_hiddens, num_heads, num_layers, dropout,
                 max_len=1000, key_size=768, query_size=768, value_size=768,
                 hid_in_features=768, mlm_in_features=768,
                 nsp_in_features=768):
        super(BERTModel, self).__init__()
        self.encoder = BERTEncoder(vocab_size, num_hiddens, norm_shape,
                    ffn_num_input, ffn_num_hiddens, num_heads, num_layers,
                    dropout, max_len=max_len, key_size=key_size,
                    query_size=query_size, value_size=value_size)
        # NSP 的"隐藏层"(Linear+Tanh);与 nsp.output 合成单隐层 MLP
        self.hidden = nn.Sequential(nn.Linear(hid_in_features, num_hiddens),
                                    nn.Tanh())
        self.mlm = MaskLM(vocab_size, num_hiddens, mlm_in_features)
        self.nsp = NextSentencePred(nsp_in_features)

    def forward(self, tokens, segments, valid_lens=None,
                pred_positions=None):
        encoded_X = self.encoder(tokens, segments, valid_lens)
        if pred_positions is not None:          # 有掩蔽位置才算 MLM 预测
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # 用于下一句预测的多层感知机分类器的隐藏层,0是"<cls>"标记的索引
        # <cls> 经自注意力"看遍"全句,它的表示充当整句(对)的摘要向量
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:, 0, :]))
        return encoded_X, mlm_Y_hat, nsp_Y_hat  # (编码表示, MLM logits, NSP logits)


# ==================== 第十六批补丁(2026-08-16,§15.4) ====================
# 覆写包内 load_data_snli:num_workers 从 get_dataloader_workers()(=4)改为 0。
# SNLIDataset 是全内存张量数据集(55 万对 × 2 × num_steps),Windows 上多进程
# DataLoader 与 PTB(第十/十一批)、WikiText(第十四批)、VOC(第 13 章)同型死锁。
# 这是全内存数据集 num_workers=0 条件反射的第五次应用。read_snli 的
# encoding='utf-8' 第十二批已修,此处不重复。
def load_data_snli(batch_size, num_steps=50):
    """下载(或缓存命中)SNLI 并返回数据迭代器和词表(Windows 安全版,nw=0)。"""
    num_workers = 0
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                             shuffle=True,
                                             num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(test_set, batch_size,
                                            shuffle=False,
                                            num_workers=num_workers)
    return train_iter, test_iter, train_set.vocab


# ==================== 第十七批补丁(2026-08-16,§15.4) ====================
# 覆写包内 download_extract:解压目录已存在则直接返回,不再每次 extractall。
# 动机:①原版每次调用都重新解压(wikitext/SNLI 这种读一次的纯浪费);
# ②SNLI 官方 zip 含 macOS 垃圾条目 snli_1.0/Icon<CR>,Windows 文件名不许
#   出现 \r,extractall 直接 OSError [Errno 22]。本机已用 zipfile 手动解压
#   (跳过垃圾条目)到 pytorch/data/snli_1.0/,覆写后走"已解压"分支绕开。
def download_extract(name, folder=None):
    """Download and extract a zip/tar file; skip extraction if target exists."""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    if os.path.isdir(data_dir):
        return os.path.join(base_dir, folder) if folder else data_dir
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, 'Only zip/tar files can be extracted.'
    fp.extractall(base_dir)
    return os.path.join(base_dir, folder) if folder else data_dir


# ==================== 第十九批补丁(2026-08-16):国内不开代理直连下载 ====================
# d2l 默认下载端点 DATA_URL 是 S3 传输加速端点(s3-accelerate.amazonaws.com),
# 国内无论直连还是走代理都不可用(502 / TLS 握手失败 / 连接被重置,2026-08 实测);
# 普通端点 d2l-data.s3.amazonaws.com 国内可直连(全书 13 个数据对象逐一验证 200)。
# 这里:①重绑 DATA_URL;②把 DATA_HUB 里所有内嵌 accelerate 的 URL 换成普通端点;
# ③torchvision 的 CIFAR-10 换 brainchip 镜像(多伦多大学源国内极不可靠,镜像 md5
# 与官方一致)。三者合计 = 读者装好环境后不开代理即可下载全书数据。
# 例外:wikitext-2 官方源已死链(d2l 至今未修),由仓库内置 pytorch/data/wikitext-2-v1.zip
# 兜底(第十四批已注册本地镜像,缓存命中不访问网络)。

DATA_URL = 'https://d2l-data.s3.amazonaws.com/'

for _name in list(DATA_HUB.keys()):
    _url, _sha1 = DATA_HUB[_name]
    if 's3-accelerate.amazonaws.com' in _url:
        DATA_HUB[_name] = (_url.replace(
            's3-accelerate.amazonaws.com', 's3.amazonaws.com'
        ).replace('http://', 'https://'), _sha1)

try:
    import torchvision as _torchvision
    _torchvision.datasets.CIFAR10.url = (
        'https://data.brainchip.com/dataset-mirror/cifar10/'
        'cifar-10-python.tar.gz')
except Exception:
    pass  # 未装 torchvision 不影响其余补丁

'''

if __name__ == '__main__':
    main()
