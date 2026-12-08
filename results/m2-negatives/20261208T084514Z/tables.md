## dev

| run | queries | ndcg@10 | recall@100 | recall@500 | mrr@10 |
|---|---|---|---|---|---|
| bm25 | 1000 | 0.3037 | 0.5626 | 0.7223 | 0.4477 |
| zeroshot-bge-small | 1000 | 0.3196 | 0.5884 | 0.7653 | 0.4762 |
| random@s1 | 1000 | 0.3282 | 0.6205 | 0.7910 | 0.4826 |
| random@s2 | 1000 | 0.3322 | 0.6197 | 0.7909 | 0.4898 |
| random@s3 | 1000 | 0.3296 | 0.6197 | 0.7898 | 0.4833 |
| in-batch@s1 | 1000 | 0.3272 | 0.6160 | 0.7872 | 0.4850 |
| in-batch@s2 | 1000 | 0.3286 | 0.6222 | 0.7898 | 0.4816 |
| in-batch@s3 | 1000 | 0.3275 | 0.6188 | 0.7901 | 0.4801 |
| bm25-hard@s1 | 1000 | 0.3161 | 0.6133 | 0.7808 | 0.4702 |
| bm25-hard@s2 | 1000 | 0.3182 | 0.6182 | 0.7851 | 0.4731 |
| bm25-hard@s3 | 1000 | 0.3139 | 0.6159 | 0.7840 | 0.4671 |
| esci-irrelevant@s1 | 1000 | 0.3332 | 0.6248 | 0.7924 | 0.4927 |
| esci-irrelevant@s2 | 1000 | 0.3323 | 0.6232 | 0.7927 | 0.4858 |
| esci-irrelevant@s3 | 1000 | 0.3333 | 0.6271 | 0.7925 | 0.4896 |
| bm25-hard-filtered@s1 | 1000 | 0.3272 | 0.6227 | 0.7887 | 0.4843 |
| bm25-hard-filtered@s2 | 1000 | 0.3266 | 0.6239 | 0.7887 | 0.4813 |
| bm25-hard-filtered@s3 | 1000 | 0.3233 | 0.6198 | 0.7893 | 0.4760 |
| zeroshot-bge-small+rerank | 1000 | 0.3917 | 0.5884 | 0.7653 | 0.5696 |
| random@s1+rerank | 1000 | 0.3891 | 0.6205 | 0.7910 | 0.5670 |
| in-batch@s1+rerank | 1000 | 0.3880 | 0.6160 | 0.7872 | 0.5647 |
| bm25-hard@s1+rerank | 1000 | 0.3922 | 0.6133 | 0.7808 | 0.5716 |
| esci-irrelevant@s1+rerank | 1000 | 0.3903 | 0.6248 | 0.7924 | 0.5655 |
| bm25-hard-filtered@s1+rerank | 1000 | 0.3920 | 0.6227 | 0.7887 | 0.5719 |

| B vs A (ndcg@10) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.3037 | 0.3196 | +0.0159 | [+0.0018, +0.0302] | 0.0291 | 0.6692 |
| zeroshot-bge-small+rerank vs bm25 | 0.3037 | 0.3917 | +0.0879 * | [+0.0747, +0.1017] | 0.0001 | 0.0078 |
| random vs bm25 | 0.3037 | 0.3300 | +0.0262 | [+0.0100, +0.0427] | 0.0018 | 0.0540 |
| in-batch vs bm25 | 0.3037 | 0.3278 | +0.0240 | [+0.0078, +0.0404] | 0.0037 | 0.1036 |
| bm25-hard vs bm25 | 0.3037 | 0.3161 | +0.0124 | [-0.0040, +0.0291] | 0.1356 | 1.0000 |
| esci-irrelevant vs bm25 | 0.3037 | 0.3329 | +0.0292 * | [+0.0129, +0.0458] | 0.0003 | 0.0099 |
| bm25-hard-filtered vs bm25 | 0.3037 | 0.3257 | +0.0220 | [+0.0059, +0.0382] | 0.0071 | 0.1846 |
| random+rerank vs bm25 | 0.3037 | 0.3891 | +0.0853 * | [+0.0717, +0.0993] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.3037 | 0.3880 | +0.0843 * | [+0.0705, +0.0984] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.3037 | 0.3922 | +0.0885 * | [+0.0744, +0.1031] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.3037 | 0.3903 | +0.0866 * | [+0.0729, +0.1008] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.3037 | 0.3920 | +0.0882 * | [+0.0744, +0.1026] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.3196 | 0.3917 | +0.0721 * | [+0.0618, +0.0825] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small | 0.3196 | 0.3300 | +0.0104 | [+0.0002, +0.0204] | 0.0457 | 0.9596 |
| in-batch vs zeroshot-bge-small | 0.3196 | 0.3278 | +0.0082 | [-0.0019, +0.0181] | 0.1076 | 1.0000 |
| bm25-hard vs zeroshot-bge-small | 0.3196 | 0.3161 | -0.0035 | [-0.0146, +0.0074] | 0.5366 | 1.0000 |
| esci-irrelevant vs zeroshot-bge-small | 0.3196 | 0.3329 | +0.0133 | [+0.0028, +0.0235] | 0.0104 | 0.2600 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.3196 | 0.3257 | +0.0061 | [-0.0043, +0.0165] | 0.2496 | 1.0000 |
| random+rerank vs zeroshot-bge-small | 0.3196 | 0.3891 | +0.0695 * | [+0.0588, +0.0800] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.3196 | 0.3880 | +0.0684 * | [+0.0578, +0.0790] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.3196 | 0.3922 | +0.0726 * | [+0.0620, +0.0832] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.3196 | 0.3903 | +0.0707 * | [+0.0601, +0.0814] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.3196 | 0.3920 | +0.0724 * | [+0.0619, +0.0831] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.3917 | 0.3300 | -0.0617 * | [-0.0748, -0.0490] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.3917 | 0.3278 | -0.0639 * | [-0.0769, -0.0513] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.3917 | 0.3161 | -0.0756 * | [-0.0894, -0.0618] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.3917 | 0.3329 | -0.0587 * | [-0.0720, -0.0460] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.3917 | 0.3257 | -0.0660 * | [-0.0790, -0.0528] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.3917 | 0.3891 | -0.0026 | [-0.0087, +0.0032] | 0.3923 | 1.0000 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.3917 | 0.3880 | -0.0036 | [-0.0097, +0.0021] | 0.2249 | 1.0000 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.3917 | 0.3922 | +0.0006 | [-0.0061, +0.0071] | 0.8682 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.3917 | 0.3903 | -0.0013 | [-0.0076, +0.0048] | 0.6654 | 1.0000 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.3917 | 0.3920 | +0.0003 | [-0.0060, +0.0064] | 0.9272 | 1.0000 |
| in-batch vs random | 0.3300 | 0.3278 | -0.0022 | [-0.0037, -0.0007] | 0.0034 | 0.0986 |
| bm25-hard vs random | 0.3300 | 0.3161 | -0.0139 * | [-0.0208, -0.0070] | 0.0004 | 0.0128 |
| esci-irrelevant vs random | 0.3300 | 0.3329 | +0.0029 | [+0.0004, +0.0055] | 0.0227 | 0.5447 |
| bm25-hard-filtered vs random | 0.3300 | 0.3257 | -0.0043 | [-0.0098, +0.0013] | 0.1328 | 1.0000 |
| random+rerank vs random | 0.3300 | 0.3891 | +0.0591 * | [+0.0468, +0.0713] | 0.0001 | 0.0078 |
| in-batch+rerank vs random | 0.3300 | 0.3880 | +0.0580 * | [+0.0459, +0.0702] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs random | 0.3300 | 0.3922 | +0.0623 * | [+0.0502, +0.0744] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.3300 | 0.3903 | +0.0604 * | [+0.0482, +0.0724] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs random | 0.3300 | 0.3920 | +0.0620 * | [+0.0498, +0.0743] | 0.0001 | 0.0078 |
| bm25-hard vs in-batch | 0.3278 | 0.3161 | -0.0117 * | [-0.0185, -0.0049] | 0.0012 | 0.0372 |
| esci-irrelevant vs in-batch | 0.3278 | 0.3329 | +0.0052 * | [+0.0027, +0.0077] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs in-batch | 0.3278 | 0.3257 | -0.0020 | [-0.0076, +0.0035] | 0.4772 | 1.0000 |
| random+rerank vs in-batch | 0.3278 | 0.3891 | +0.0613 * | [+0.0491, +0.0735] | 0.0001 | 0.0078 |
| in-batch+rerank vs in-batch | 0.3278 | 0.3880 | +0.0603 * | [+0.0481, +0.0724] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs in-batch | 0.3278 | 0.3922 | +0.0645 * | [+0.0524, +0.0767] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.3278 | 0.3903 | +0.0626 * | [+0.0505, +0.0746] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch | 0.3278 | 0.3920 | +0.0642 * | [+0.0520, +0.0764] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25-hard | 0.3161 | 0.3329 | +0.0168 * | [+0.0107, +0.0231] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25-hard | 0.3161 | 0.3257 | +0.0096 * | [+0.0067, +0.0126] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.3161 | 0.3891 | +0.0730 * | [+0.0604, +0.0859] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.3161 | 0.3880 | +0.0719 * | [+0.0594, +0.0849] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.3161 | 0.3922 | +0.0761 * | [+0.0638, +0.0888] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard | 0.3161 | 0.3903 | +0.0742 * | [+0.0618, +0.0869] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.3161 | 0.3920 | +0.0759 * | [+0.0633, +0.0887] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.3329 | 0.3257 | -0.0072 | [-0.0122, -0.0022] | 0.0055 | 0.1485 |
| random+rerank vs esci-irrelevant | 0.3329 | 0.3891 | +0.0561 * | [+0.0439, +0.0682] | 0.0001 | 0.0078 |
| in-batch+rerank vs esci-irrelevant | 0.3329 | 0.3880 | +0.0551 * | [+0.0430, +0.0672] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.3329 | 0.3922 | +0.0593 * | [+0.0474, +0.0713] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.3329 | 0.3903 | +0.0574 * | [+0.0454, +0.0694] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.3329 | 0.3920 | +0.0591 * | [+0.0469, +0.0712] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard-filtered | 0.3257 | 0.3891 | +0.0633 * | [+0.0512, +0.0757] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard-filtered | 0.3257 | 0.3880 | +0.0623 * | [+0.0501, +0.0745] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.3257 | 0.3922 | +0.0665 * | [+0.0546, +0.0787] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.3257 | 0.3903 | +0.0646 * | [+0.0526, +0.0768] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.3257 | 0.3920 | +0.0663 * | [+0.0541, +0.0786] | 0.0001 | 0.0078 |
| in-batch+rerank vs random+rerank | 0.3891 | 0.3880 | -0.0010 | [-0.0029, +0.0007] | 0.2818 | 1.0000 |
| bm25-hard+rerank vs random+rerank | 0.3891 | 0.3922 | +0.0032 | [-0.0015, +0.0079] | 0.1823 | 1.0000 |
| esci-irrelevant+rerank vs random+rerank | 0.3891 | 0.3903 | +0.0013 | [-0.0007, +0.0033] | 0.2074 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.3891 | 0.3920 | +0.0029 | [-0.0011, +0.0069] | 0.1493 | 1.0000 |
| bm25-hard+rerank vs in-batch+rerank | 0.3880 | 0.3922 | +0.0042 | [-0.0004, +0.0088] | 0.0747 | 1.0000 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.3880 | 0.3903 | +0.0023 | [+0.0002, +0.0046] | 0.0398 | 0.8755 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.3880 | 0.3920 | +0.0040 | [-0.0000, +0.0079] | 0.0475 | 0.9596 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.3922 | 0.3903 | -0.0019 | [-0.0064, +0.0025] | 0.4003 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.3922 | 0.3920 | -0.0003 | [-0.0028, +0.0024] | 0.8491 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.3903 | 0.3920 | +0.0016 | [-0.0022, +0.0055] | 0.4046 | 1.0000 |

| B vs A (recall@100) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.5626 | 0.5884 | +0.0257 | [+0.0087, +0.0432] | 0.0029 | 0.1131 |
| zeroshot-bge-small+rerank vs bm25 | 0.5626 | 0.5884 | +0.0257 | [+0.0087, +0.0432] | 0.0029 | 0.1131 |
| random vs bm25 | 0.5626 | 0.6200 | +0.0573 * | [+0.0376, +0.0772] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.5626 | 0.6190 | +0.0564 * | [+0.0367, +0.0761] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.5626 | 0.6158 | +0.0532 * | [+0.0330, +0.0738] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.5626 | 0.6250 | +0.0624 * | [+0.0428, +0.0823] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.5626 | 0.6221 | +0.0595 * | [+0.0394, +0.0797] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.5626 | 0.6205 | +0.0579 * | [+0.0380, +0.0779] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.5626 | 0.6160 | +0.0534 * | [+0.0336, +0.0734] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.5626 | 0.6133 | +0.0506 * | [+0.0303, +0.0713] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.5626 | 0.6248 | +0.0622 * | [+0.0425, +0.0822] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.5626 | 0.6227 | +0.0600 * | [+0.0399, +0.0804] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.5884 | 0.5884 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| random vs zeroshot-bge-small | 0.5884 | 0.6200 | +0.0316 * | [+0.0179, +0.0451] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small | 0.5884 | 0.6190 | +0.0306 * | [+0.0171, +0.0440] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small | 0.5884 | 0.6158 | +0.0274 * | [+0.0130, +0.0422] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small | 0.5884 | 0.6250 | +0.0367 * | [+0.0232, +0.0502] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.5884 | 0.6221 | +0.0337 * | [+0.0198, +0.0481] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small | 0.5884 | 0.6205 | +0.0322 * | [+0.0184, +0.0457] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.5884 | 0.6160 | +0.0277 * | [+0.0140, +0.0410] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.5884 | 0.6133 | +0.0249 * | [+0.0103, +0.0397] | 0.0009 | 0.0387 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.5884 | 0.6248 | +0.0365 * | [+0.0228, +0.0502] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.5884 | 0.6227 | +0.0343 * | [+0.0200, +0.0491] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.5884 | 0.6200 | +0.0316 * | [+0.0179, +0.0451] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.5884 | 0.6190 | +0.0306 * | [+0.0171, +0.0440] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.5884 | 0.6158 | +0.0274 * | [+0.0130, +0.0422] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.5884 | 0.6250 | +0.0367 * | [+0.0232, +0.0502] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.5884 | 0.6221 | +0.0337 * | [+0.0198, +0.0481] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.5884 | 0.6205 | +0.0322 * | [+0.0184, +0.0457] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.5884 | 0.6160 | +0.0277 * | [+0.0140, +0.0410] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.5884 | 0.6133 | +0.0249 * | [+0.0103, +0.0397] | 0.0009 | 0.0387 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.5884 | 0.6248 | +0.0365 * | [+0.0228, +0.0502] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.5884 | 0.6227 | +0.0343 * | [+0.0200, +0.0491] | 0.0001 | 0.0078 |
| in-batch vs random | 0.6200 | 0.6190 | -0.0010 | [-0.0033, +0.0013] | 0.4081 | 1.0000 |
| bm25-hard vs random | 0.6200 | 0.6158 | -0.0042 | [-0.0125, +0.0044] | 0.3352 | 1.0000 |
| esci-irrelevant vs random | 0.6200 | 0.6250 | +0.0051 | [+0.0019, +0.0084] | 0.0016 | 0.0656 |
| bm25-hard-filtered vs random | 0.6200 | 0.6221 | +0.0021 | [-0.0053, +0.0099] | 0.5868 | 1.0000 |
| random+rerank vs random | 0.6200 | 0.6205 | +0.0006 | [-0.0020, +0.0030] | 0.6574 | 1.0000 |
| in-batch+rerank vs random | 0.6200 | 0.6160 | -0.0040 | [-0.0074, -0.0007] | 0.0175 | 0.5599 |
| bm25-hard+rerank vs random | 0.6200 | 0.6133 | -0.0067 | [-0.0155, +0.0024] | 0.1488 | 1.0000 |
| esci-irrelevant+rerank vs random | 0.6200 | 0.6248 | +0.0049 | [+0.0016, +0.0084] | 0.0035 | 0.1295 |
| bm25-hard-filtered+rerank vs random | 0.6200 | 0.6227 | +0.0027 | [-0.0053, +0.0111] | 0.5227 | 1.0000 |
| bm25-hard vs in-batch | 0.6190 | 0.6158 | -0.0032 | [-0.0114, +0.0053] | 0.4547 | 1.0000 |
| esci-irrelevant vs in-batch | 0.6190 | 0.6250 | +0.0061 * | [+0.0026, +0.0096] | 0.0005 | 0.0220 |
| bm25-hard-filtered vs in-batch | 0.6190 | 0.6221 | +0.0031 | [-0.0040, +0.0108] | 0.4167 | 1.0000 |
| random+rerank vs in-batch | 0.6190 | 0.6205 | +0.0015 | [-0.0015, +0.0046] | 0.3145 | 1.0000 |
| in-batch+rerank vs in-batch | 0.6190 | 0.6160 | -0.0030 | [-0.0054, -0.0006] | 0.0115 | 0.3876 |
| bm25-hard+rerank vs in-batch | 0.6190 | 0.6133 | -0.0057 | [-0.0144, +0.0034] | 0.2165 | 1.0000 |
| esci-irrelevant+rerank vs in-batch | 0.6190 | 0.6248 | +0.0059 | [+0.0022, +0.0098] | 0.0016 | 0.0656 |
| bm25-hard-filtered+rerank vs in-batch | 0.6190 | 0.6227 | +0.0037 | [-0.0041, +0.0119] | 0.3755 | 1.0000 |
| esci-irrelevant vs bm25-hard | 0.6158 | 0.6250 | +0.0093 | [+0.0012, +0.0169] | 0.0208 | 0.6447 |
| bm25-hard-filtered vs bm25-hard | 0.6158 | 0.6221 | +0.0063 * | [+0.0028, +0.0098] | 0.0003 | 0.0135 |
| random+rerank vs bm25-hard | 0.6158 | 0.6205 | +0.0047 | [-0.0044, +0.0135] | 0.3058 | 1.0000 |
| in-batch+rerank vs bm25-hard | 0.6158 | 0.6160 | +0.0002 | [-0.0089, +0.0088] | 0.9621 | 1.0000 |
| bm25-hard+rerank vs bm25-hard | 0.6158 | 0.6133 | -0.0025 | [-0.0050, -0.0000] | 0.0439 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard | 0.6158 | 0.6248 | +0.0091 | [+0.0004, +0.0173] | 0.0336 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.6158 | 0.6227 | +0.0069 * | [+0.0029, +0.0108] | 0.0002 | 0.0092 |
| bm25-hard-filtered vs esci-irrelevant | 0.6250 | 0.6221 | -0.0029 | [-0.0098, +0.0043] | 0.4209 | 1.0000 |
| random+rerank vs esci-irrelevant | 0.6250 | 0.6205 | -0.0045 | [-0.0090, -0.0005] | 0.0351 | 1.0000 |
| in-batch+rerank vs esci-irrelevant | 0.6250 | 0.6160 | -0.0090 * | [-0.0135, -0.0048] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.6250 | 0.6133 | -0.0118 | [-0.0202, -0.0031] | 0.0071 | 0.2556 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.6250 | 0.6248 | -0.0002 | [-0.0027, +0.0022] | 0.8792 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.6250 | 0.6227 | -0.0024 | [-0.0100, +0.0054] | 0.5485 | 1.0000 |
| random+rerank vs bm25-hard-filtered | 0.6221 | 0.6205 | -0.0016 | [-0.0099, +0.0065] | 0.7054 | 1.0000 |
| in-batch+rerank vs bm25-hard-filtered | 0.6221 | 0.6160 | -0.0061 | [-0.0144, +0.0017] | 0.1448 | 1.0000 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.6221 | 0.6133 | -0.0088 * | [-0.0133, -0.0042] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.6221 | 0.6248 | +0.0028 | [-0.0050, +0.0103] | 0.4801 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.6221 | 0.6227 | +0.0006 | [-0.0016, +0.0028] | 0.6352 | 1.0000 |
| in-batch+rerank vs random+rerank | 0.6205 | 0.6160 | -0.0045 | [-0.0080, -0.0012] | 0.0075 | 0.2625 |
| bm25-hard+rerank vs random+rerank | 0.6205 | 0.6133 | -0.0073 | [-0.0166, +0.0025] | 0.1385 | 1.0000 |
| esci-irrelevant+rerank vs random+rerank | 0.6205 | 0.6248 | +0.0043 | [+0.0003, +0.0087] | 0.0418 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.6205 | 0.6227 | +0.0021 | [-0.0065, +0.0111] | 0.6391 | 1.0000 |
| bm25-hard+rerank vs in-batch+rerank | 0.6160 | 0.6133 | -0.0028 | [-0.0118, +0.0069] | 0.5658 | 1.0000 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.6160 | 0.6248 | +0.0088 * | [+0.0047, +0.0133] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.6160 | 0.6227 | +0.0066 | [-0.0017, +0.0154] | 0.1333 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.6133 | 0.6248 | +0.0116 | [+0.0024, +0.0206] | 0.0114 | 0.3876 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.6133 | 0.6227 | +0.0094 * | [+0.0049, +0.0138] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.6248 | 0.6227 | -0.0022 | [-0.0103, +0.0063] | 0.6055 | 1.0000 |

| B vs A (recall@500) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.7223 | 0.7653 | +0.0430 * | [+0.0266, +0.0596] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs bm25 | 0.7223 | 0.7653 | +0.0430 * | [+0.0266, +0.0596] | 0.0001 | 0.0078 |
| random vs bm25 | 0.7223 | 0.7906 | +0.0682 * | [+0.0508, +0.0857] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.7223 | 0.7890 | +0.0667 * | [+0.0492, +0.0843] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.7223 | 0.7833 | +0.0610 * | [+0.0428, +0.0793] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.7223 | 0.7925 | +0.0702 * | [+0.0528, +0.0879] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.7223 | 0.7889 | +0.0665 * | [+0.0485, +0.0845] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.7223 | 0.7910 | +0.0686 * | [+0.0510, +0.0862] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.7223 | 0.7872 | +0.0649 * | [+0.0471, +0.0825] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.7223 | 0.7808 | +0.0585 * | [+0.0400, +0.0768] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.7223 | 0.7924 | +0.0701 * | [+0.0527, +0.0878] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.7223 | 0.7887 | +0.0664 * | [+0.0484, +0.0844] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.7653 | 0.7653 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| random vs zeroshot-bge-small | 0.7653 | 0.7906 | +0.0252 * | [+0.0145, +0.0358] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small | 0.7653 | 0.7890 | +0.0237 * | [+0.0128, +0.0345] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small | 0.7653 | 0.7833 | +0.0180 | [+0.0067, +0.0293] | 0.0014 | 0.0574 |
| esci-irrelevant vs zeroshot-bge-small | 0.7653 | 0.7925 | +0.0272 * | [+0.0164, +0.0379] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.7653 | 0.7889 | +0.0235 * | [+0.0126, +0.0347] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small | 0.7653 | 0.7910 | +0.0256 * | [+0.0145, +0.0365] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.7653 | 0.7872 | +0.0218 * | [+0.0109, +0.0327] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.7653 | 0.7808 | +0.0155 | [+0.0041, +0.0269] | 0.0094 | 0.3102 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.7653 | 0.7924 | +0.0271 * | [+0.0161, +0.0380] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.7653 | 0.7887 | +0.0234 * | [+0.0121, +0.0347] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.7653 | 0.7906 | +0.0252 * | [+0.0145, +0.0358] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.7653 | 0.7890 | +0.0237 * | [+0.0128, +0.0345] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.7653 | 0.7833 | +0.0180 | [+0.0067, +0.0293] | 0.0014 | 0.0574 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.7653 | 0.7925 | +0.0272 * | [+0.0164, +0.0379] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.7653 | 0.7889 | +0.0235 * | [+0.0126, +0.0347] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.7653 | 0.7910 | +0.0256 * | [+0.0145, +0.0365] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.7653 | 0.7872 | +0.0218 * | [+0.0109, +0.0327] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.7653 | 0.7808 | +0.0155 | [+0.0041, +0.0269] | 0.0094 | 0.3102 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.7653 | 0.7924 | +0.0271 * | [+0.0161, +0.0380] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.7653 | 0.7887 | +0.0234 * | [+0.0121, +0.0347] | 0.0001 | 0.0078 |
| in-batch vs random | 0.7906 | 0.7890 | -0.0015 | [-0.0034, +0.0002] | 0.0928 | 1.0000 |
| bm25-hard vs random | 0.7906 | 0.7833 | -0.0072 | [-0.0130, -0.0018] | 0.0118 | 0.3540 |
| esci-irrelevant vs random | 0.7906 | 0.7925 | +0.0020 | [-0.0004, +0.0044] | 0.1057 | 1.0000 |
| bm25-hard-filtered vs random | 0.7906 | 0.7889 | -0.0017 | [-0.0064, +0.0029] | 0.4774 | 1.0000 |
| random+rerank vs random | 0.7906 | 0.7910 | +0.0004 | [-0.0016, +0.0026] | 0.7255 | 1.0000 |
| in-batch+rerank vs random | 0.7906 | 0.7872 | -0.0034 | [-0.0061, -0.0007] | 0.0138 | 0.3864 |
| bm25-hard+rerank vs random | 0.7906 | 0.7808 | -0.0097 | [-0.0160, -0.0038] | 0.0015 | 0.0585 |
| esci-irrelevant+rerank vs random | 0.7906 | 0.7924 | +0.0019 | [-0.0013, +0.0051] | 0.2636 | 1.0000 |
| bm25-hard-filtered+rerank vs random | 0.7906 | 0.7887 | -0.0019 | [-0.0070, +0.0031] | 0.4746 | 1.0000 |
| bm25-hard vs in-batch | 0.7890 | 0.7833 | -0.0057 | [-0.0115, -0.0001] | 0.0521 | 1.0000 |
| esci-irrelevant vs in-batch | 0.7890 | 0.7925 | +0.0035 * | [+0.0016, +0.0055] | 0.0006 | 0.0252 |
| bm25-hard-filtered vs in-batch | 0.7890 | 0.7889 | -0.0002 | [-0.0049, +0.0045] | 0.9470 | 1.0000 |
| random+rerank vs in-batch | 0.7890 | 0.7910 | +0.0019 | [-0.0000, +0.0039] | 0.0561 | 1.0000 |
| in-batch+rerank vs in-batch | 0.7890 | 0.7872 | -0.0018 | [-0.0041, +0.0002] | 0.0884 | 1.0000 |
| bm25-hard+rerank vs in-batch | 0.7890 | 0.7808 | -0.0082 | [-0.0144, -0.0023] | 0.0072 | 0.2448 |
| esci-irrelevant+rerank vs in-batch | 0.7890 | 0.7924 | +0.0034 | [+0.0008, +0.0062] | 0.0112 | 0.3472 |
| bm25-hard-filtered+rerank vs in-batch | 0.7890 | 0.7887 | -0.0003 | [-0.0055, +0.0047] | 0.9007 | 1.0000 |
| esci-irrelevant vs bm25-hard | 0.7833 | 0.7925 | +0.0092 * | [+0.0038, +0.0148] | 0.0005 | 0.0215 |
| bm25-hard-filtered vs bm25-hard | 0.7833 | 0.7889 | +0.0055 * | [+0.0032, +0.0079] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.7833 | 0.7910 | +0.0076 | [+0.0017, +0.0137] | 0.0132 | 0.3828 |
| in-batch+rerank vs bm25-hard | 0.7833 | 0.7872 | +0.0038 | [-0.0019, +0.0096] | 0.2104 | 1.0000 |
| bm25-hard+rerank vs bm25-hard | 0.7833 | 0.7808 | -0.0025 | [-0.0047, -0.0007] | 0.0065 | 0.2275 |
| esci-irrelevant+rerank vs bm25-hard | 0.7833 | 0.7924 | +0.0091 | [+0.0033, +0.0151] | 0.0016 | 0.0608 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.7833 | 0.7887 | +0.0054 * | [+0.0029, +0.0079] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.7925 | 0.7889 | -0.0037 | [-0.0081, +0.0007] | 0.1020 | 1.0000 |
| random+rerank vs esci-irrelevant | 0.7925 | 0.7910 | -0.0016 | [-0.0042, +0.0009] | 0.2235 | 1.0000 |
| in-batch+rerank vs esci-irrelevant | 0.7925 | 0.7872 | -0.0054 * | [-0.0085, -0.0025] | 0.0003 | 0.0135 |
| bm25-hard+rerank vs esci-irrelevant | 0.7925 | 0.7808 | -0.0117 * | [-0.0178, -0.0060] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.7925 | 0.7924 | -0.0001 | [-0.0021, +0.0019] | 0.9171 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.7925 | 0.7887 | -0.0039 | [-0.0088, +0.0009] | 0.1227 | 1.0000 |
| random+rerank vs bm25-hard-filtered | 0.7889 | 0.7910 | +0.0021 | [-0.0030, +0.0073] | 0.4322 | 1.0000 |
| in-batch+rerank vs bm25-hard-filtered | 0.7889 | 0.7872 | -0.0017 | [-0.0066, +0.0031] | 0.4988 | 1.0000 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.7889 | 0.7808 | -0.0080 * | [-0.0116, -0.0049] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.7889 | 0.7924 | +0.0036 | [-0.0014, +0.0087] | 0.1624 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.7889 | 0.7887 | -0.0002 | [-0.0015, +0.0010] | 0.7887 | 1.0000 |
| in-batch+rerank vs random+rerank | 0.7910 | 0.7872 | -0.0038 | [-0.0072, -0.0007] | 0.0160 | 0.4320 |
| bm25-hard+rerank vs random+rerank | 0.7910 | 0.7808 | -0.0101 | [-0.0167, -0.0038] | 0.0017 | 0.0612 |
| esci-irrelevant+rerank vs random+rerank | 0.7910 | 0.7924 | +0.0015 | [-0.0014, +0.0045] | 0.3348 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.7910 | 0.7887 | -0.0023 | [-0.0078, +0.0032] | 0.4224 | 1.0000 |
| bm25-hard+rerank vs in-batch+rerank | 0.7872 | 0.7808 | -0.0063 | [-0.0127, -0.0003] | 0.0465 | 1.0000 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.7872 | 0.7924 | +0.0053 | [+0.0020, +0.0089] | 0.0016 | 0.0608 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.7872 | 0.7887 | +0.0015 | [-0.0037, +0.0067] | 0.5764 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.7808 | 0.7924 | +0.0116 * | [+0.0054, +0.0181] | 0.0003 | 0.0135 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.7808 | 0.7887 | +0.0079 * | [+0.0046, +0.0115] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.7924 | 0.7887 | -0.0037 | [-0.0093, +0.0015] | 0.1818 | 1.0000 |

| B vs A (mrr@10) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.4477 | 0.4762 | +0.0286 | [+0.0041, +0.0535] | 0.0215 | 0.6234 |
| zeroshot-bge-small+rerank vs bm25 | 0.4477 | 0.5696 | +0.1220 * | [+0.0988, +0.1456] | 0.0001 | 0.0078 |
| random vs bm25 | 0.4477 | 0.4852 | +0.0375 | [+0.0113, +0.0644] | 0.0058 | 0.1914 |
| in-batch vs bm25 | 0.4477 | 0.4822 | +0.0346 | [+0.0083, +0.0614] | 0.0105 | 0.3360 |
| bm25-hard vs bm25 | 0.4477 | 0.4701 | +0.0225 | [-0.0036, +0.0492] | 0.0919 | 1.0000 |
| esci-irrelevant vs bm25 | 0.4477 | 0.4893 | +0.0417 | [+0.0151, +0.0682] | 0.0027 | 0.0945 |
| bm25-hard-filtered vs bm25 | 0.4477 | 0.4805 | +0.0329 | [+0.0070, +0.0589] | 0.0124 | 0.3844 |
| random+rerank vs bm25 | 0.4477 | 0.5670 | +0.1194 * | [+0.0957, +0.1439] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.4477 | 0.5647 | +0.1170 * | [+0.0931, +0.1417] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.4477 | 0.5716 | +0.1239 * | [+0.1002, +0.1489] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.4477 | 0.5655 | +0.1179 * | [+0.0938, +0.1429] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.4477 | 0.5719 | +0.1242 * | [+0.1003, +0.1493] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.4762 | 0.5696 | +0.0934 * | [+0.0730, +0.1142] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small | 0.4762 | 0.4852 | +0.0089 | [-0.0103, +0.0282] | 0.3579 | 1.0000 |
| in-batch vs zeroshot-bge-small | 0.4762 | 0.4822 | +0.0060 | [-0.0129, +0.0248] | 0.5334 | 1.0000 |
| bm25-hard vs zeroshot-bge-small | 0.4762 | 0.4701 | -0.0061 | [-0.0264, +0.0148] | 0.5516 | 1.0000 |
| esci-irrelevant vs zeroshot-bge-small | 0.4762 | 0.4893 | +0.0131 | [-0.0061, +0.0322] | 0.1774 | 1.0000 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.4762 | 0.4805 | +0.0043 | [-0.0153, +0.0244] | 0.6638 | 1.0000 |
| random+rerank vs zeroshot-bge-small | 0.4762 | 0.5670 | +0.0908 * | [+0.0701, +0.1113] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.4762 | 0.5647 | +0.0885 * | [+0.0678, +0.1092] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.4762 | 0.5716 | +0.0954 * | [+0.0745, +0.1162] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.4762 | 0.5655 | +0.0893 * | [+0.0683, +0.1100] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.4762 | 0.5719 | +0.0957 * | [+0.0750, +0.1167] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.5696 | 0.4852 | -0.0844 * | [-0.1078, -0.0614] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.5696 | 0.4822 | -0.0874 * | [-0.1103, -0.0646] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.5696 | 0.4701 | -0.0995 * | [-0.1236, -0.0755] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.5696 | 0.4893 | -0.0803 * | [-0.1032, -0.0574] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.5696 | 0.4805 | -0.0891 * | [-0.1129, -0.0654] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.5696 | 0.5670 | -0.0026 | [-0.0133, +0.0079] | 0.6347 | 1.0000 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.5696 | 0.5647 | -0.0049 | [-0.0156, +0.0056] | 0.3654 | 1.0000 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.5696 | 0.5716 | +0.0020 | [-0.0104, +0.0140] | 0.7543 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.5696 | 0.5655 | -0.0041 | [-0.0155, +0.0070] | 0.4724 | 1.0000 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.5696 | 0.5719 | +0.0023 | [-0.0091, +0.0137] | 0.6965 | 1.0000 |
| in-batch vs random | 0.4852 | 0.4822 | -0.0030 | [-0.0064, +0.0004] | 0.0840 | 1.0000 |
| bm25-hard vs random | 0.4852 | 0.4701 | -0.0151 | [-0.0295, -0.0011] | 0.0361 | 1.0000 |
| esci-irrelevant vs random | 0.4852 | 0.4893 | +0.0041 | [-0.0018, +0.0103] | 0.1895 | 1.0000 |
| bm25-hard-filtered vs random | 0.4852 | 0.4805 | -0.0047 | [-0.0171, +0.0077] | 0.4576 | 1.0000 |
| random+rerank vs random | 0.4852 | 0.5670 | +0.0819 * | [+0.0602, +0.1040] | 0.0001 | 0.0078 |
| in-batch+rerank vs random | 0.4852 | 0.5647 | +0.0795 * | [+0.0577, +0.1016] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs random | 0.4852 | 0.5716 | +0.0864 * | [+0.0648, +0.1087] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.4852 | 0.5655 | +0.0803 * | [+0.0590, +0.1024] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs random | 0.4852 | 0.5719 | +0.0867 * | [+0.0649, +0.1093] | 0.0001 | 0.0078 |
| bm25-hard vs in-batch | 0.4822 | 0.4701 | -0.0121 | [-0.0263, +0.0017] | 0.0879 | 1.0000 |
| esci-irrelevant vs in-batch | 0.4822 | 0.4893 | +0.0071 | [+0.0012, +0.0132] | 0.0182 | 0.5459 |
| bm25-hard-filtered vs in-batch | 0.4822 | 0.4805 | -0.0017 | [-0.0142, +0.0109] | 0.7805 | 1.0000 |
| random+rerank vs in-batch | 0.4822 | 0.5670 | +0.0848 * | [+0.0633, +0.1069] | 0.0001 | 0.0078 |
| in-batch+rerank vs in-batch | 0.4822 | 0.5647 | +0.0825 * | [+0.0610, +0.1045] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs in-batch | 0.4822 | 0.5716 | +0.0894 * | [+0.0678, +0.1115] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.4822 | 0.5655 | +0.0833 * | [+0.0622, +0.1052] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch | 0.4822 | 0.5719 | +0.0897 * | [+0.0679, +0.1120] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25-hard | 0.4701 | 0.4893 | +0.0192 | [+0.0061, +0.0323] | 0.0043 | 0.1462 |
| bm25-hard-filtered vs bm25-hard | 0.4701 | 0.4805 | +0.0104 | [+0.0037, +0.0173] | 0.0025 | 0.0900 |
| random+rerank vs bm25-hard | 0.4701 | 0.5670 | +0.0969 * | [+0.0744, +0.1201] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.4701 | 0.5647 | +0.0946 * | [+0.0721, +0.1175] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.4701 | 0.5716 | +0.1015 * | [+0.0787, +0.1248] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard | 0.4701 | 0.5655 | +0.0954 * | [+0.0731, +0.1183] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.4701 | 0.5719 | +0.1018 * | [+0.0790, +0.1253] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.4893 | 0.4805 | -0.0088 | [-0.0202, +0.0027] | 0.1276 | 1.0000 |
| random+rerank vs esci-irrelevant | 0.4893 | 0.5670 | +0.0777 * | [+0.0561, +0.1000] | 0.0001 | 0.0078 |
| in-batch+rerank vs esci-irrelevant | 0.4893 | 0.5647 | +0.0754 * | [+0.0536, +0.0977] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.4893 | 0.5716 | +0.0823 * | [+0.0606, +0.1046] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.4893 | 0.5655 | +0.0762 * | [+0.0549, +0.0981] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.4893 | 0.5719 | +0.0826 * | [+0.0609, +0.1051] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard-filtered | 0.4805 | 0.5670 | +0.0865 * | [+0.0643, +0.1092] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard-filtered | 0.4805 | 0.5647 | +0.0842 * | [+0.0623, +0.1070] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.4805 | 0.5716 | +0.0911 * | [+0.0688, +0.1138] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.4805 | 0.5655 | +0.0850 * | [+0.0630, +0.1075] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.4805 | 0.5719 | +0.0914 * | [+0.0695, +0.1144] | 0.0001 | 0.0078 |
| in-batch+rerank vs random+rerank | 0.5670 | 0.5647 | -0.0023 | [-0.0058, +0.0004] | 0.1640 | 1.0000 |
| bm25-hard+rerank vs random+rerank | 0.5670 | 0.5716 | +0.0045 | [-0.0035, +0.0124] | 0.2650 | 1.0000 |
| esci-irrelevant+rerank vs random+rerank | 0.5670 | 0.5655 | -0.0015 | [-0.0057, +0.0023] | 0.4685 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.5670 | 0.5719 | +0.0049 | [-0.0017, +0.0116] | 0.1602 | 1.0000 |
| bm25-hard+rerank vs in-batch+rerank | 0.5647 | 0.5716 | +0.0069 | [-0.0013, +0.0148] | 0.0930 | 1.0000 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.5647 | 0.5655 | +0.0008 | [-0.0035, +0.0050] | 0.7217 | 1.0000 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.5647 | 0.5719 | +0.0072 | [+0.0004, +0.0141] | 0.0393 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.5716 | 0.5655 | -0.0061 | [-0.0139, +0.0017] | 0.1244 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.5716 | 0.5719 | +0.0003 | [-0.0044, +0.0055] | 0.9041 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.5655 | 0.5719 | +0.0064 | [+0.0001, +0.0131] | 0.0561 | 1.0000 |

## test

| run | queries | ndcg@10 | recall@100 | recall@500 | mrr@10 |
|---|---|---|---|---|---|
| bm25 | 8956 | 0.3194 | 0.5815 | 0.7389 | 0.4622 |
| zeroshot-bge-small | 8956 | 0.3361 | 0.6127 | 0.7735 | 0.4942 |
| random@s1 | 8956 | 0.3422 | 0.6299 | 0.7954 | 0.4968 |
| random@s2 | 8956 | 0.3435 | 0.6304 | 0.7963 | 0.4998 |
| random@s3 | 8956 | 0.3418 | 0.6296 | 0.7957 | 0.4975 |
| in-batch@s1 | 8956 | 0.3405 | 0.6283 | 0.7937 | 0.4946 |
| in-batch@s2 | 8956 | 0.3419 | 0.6288 | 0.7953 | 0.4959 |
| in-batch@s3 | 8956 | 0.3416 | 0.6284 | 0.7944 | 0.4962 |
| bm25-hard@s1 | 8956 | 0.3318 | 0.6157 | 0.7866 | 0.4825 |
| bm25-hard@s2 | 8956 | 0.3343 | 0.6182 | 0.7883 | 0.4860 |
| bm25-hard@s3 | 8956 | 0.3311 | 0.6169 | 0.7869 | 0.4826 |
| esci-irrelevant@s1 | 8956 | 0.3460 | 0.6323 | 0.7948 | 0.5027 |
| esci-irrelevant@s2 | 8956 | 0.3462 | 0.6322 | 0.7953 | 0.5034 |
| esci-irrelevant@s3 | 8956 | 0.3452 | 0.6307 | 0.7945 | 0.5021 |
| bm25-hard-filtered@s1 | 8956 | 0.3411 | 0.6268 | 0.7922 | 0.4959 |
| bm25-hard-filtered@s2 | 8956 | 0.3412 | 0.6266 | 0.7925 | 0.4955 |
| bm25-hard-filtered@s3 | 8956 | 0.3394 | 0.6247 | 0.7919 | 0.4933 |
| zeroshot-bge-small+rerank | 8956 | 0.3971 | 0.6127 | 0.7735 | 0.5658 |
| random@s1+rerank | 8956 | 0.3947 | 0.6299 | 0.7954 | 0.5663 |
| in-batch@s1+rerank | 8956 | 0.3947 | 0.6283 | 0.7937 | 0.5653 |
| bm25-hard@s1+rerank | 8956 | 0.3969 | 0.6157 | 0.7866 | 0.5674 |
| esci-irrelevant@s1+rerank | 8956 | 0.3956 | 0.6323 | 0.7948 | 0.5661 |
| bm25-hard-filtered@s1+rerank | 8956 | 0.3976 | 0.6268 | 0.7922 | 0.5676 |

| B vs A (ndcg@10) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.3194 | 0.3361 | +0.0167 * | [+0.0122, +0.0213] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs bm25 | 0.3194 | 0.3971 | +0.0777 * | [+0.0736, +0.0818] | 0.0001 | 0.0078 |
| random vs bm25 | 0.3194 | 0.3425 | +0.0232 * | [+0.0180, +0.0284] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.3194 | 0.3414 | +0.0220 * | [+0.0168, +0.0272] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.3194 | 0.3324 | +0.0130 * | [+0.0076, +0.0185] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.3194 | 0.3458 | +0.0264 * | [+0.0212, +0.0316] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.3194 | 0.3406 | +0.0212 * | [+0.0159, +0.0266] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.3194 | 0.3947 | +0.0753 * | [+0.0708, +0.0797] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.3194 | 0.3947 | +0.0753 * | [+0.0709, +0.0797] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.3194 | 0.3969 | +0.0776 * | [+0.0730, +0.0820] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.3194 | 0.3956 | +0.0762 * | [+0.0717, +0.0806] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.3194 | 0.3976 | +0.0782 * | [+0.0737, +0.0827] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.3361 | 0.3971 | +0.0610 * | [+0.0573, +0.0647] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small | 0.3361 | 0.3425 | +0.0064 * | [+0.0031, +0.0098] | 0.0003 | 0.0078 |
| in-batch vs zeroshot-bge-small | 0.3361 | 0.3414 | +0.0052 * | [+0.0020, +0.0086] | 0.0022 | 0.0330 |
| bm25-hard vs zeroshot-bge-small | 0.3361 | 0.3324 | -0.0037 | [-0.0073, -0.0001] | 0.0430 | 0.3440 |
| esci-irrelevant vs zeroshot-bge-small | 0.3361 | 0.3458 | +0.0097 * | [+0.0063, +0.0131] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.3361 | 0.3406 | +0.0044 | [+0.0010, +0.0080] | 0.0107 | 0.1498 |
| random+rerank vs zeroshot-bge-small | 0.3361 | 0.3947 | +0.0586 * | [+0.0548, +0.0624] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.3361 | 0.3947 | +0.0586 * | [+0.0549, +0.0624] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.3361 | 0.3969 | +0.0608 * | [+0.0571, +0.0646] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.3361 | 0.3956 | +0.0595 * | [+0.0557, +0.0633] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.3361 | 0.3976 | +0.0615 * | [+0.0577, +0.0653] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.3971 | 0.3425 | -0.0545 * | [-0.0590, -0.0502] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.3971 | 0.3414 | -0.0557 * | [-0.0601, -0.0514] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.3971 | 0.3324 | -0.0647 * | [-0.0692, -0.0601] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.3971 | 0.3458 | -0.0513 * | [-0.0557, -0.0469] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.3971 | 0.3406 | -0.0565 * | [-0.0609, -0.0521] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.3971 | 0.3947 | -0.0024 | [-0.0044, -0.0004] | 0.0180 | 0.2340 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.3971 | 0.3947 | -0.0024 | [-0.0043, -0.0004] | 0.0194 | 0.2340 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.3971 | 0.3969 | -0.0001 | [-0.0023, +0.0020] | 0.9035 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.3971 | 0.3956 | -0.0015 | [-0.0034, +0.0005] | 0.1414 | 0.8483 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.3971 | 0.3976 | +0.0005 | [-0.0015, +0.0025] | 0.6056 | 1.0000 |
| in-batch vs random | 0.3425 | 0.3414 | -0.0012 * | [-0.0017, -0.0006] | 0.0001 | 0.0078 |
| bm25-hard vs random | 0.3425 | 0.3324 | -0.0101 * | [-0.0124, -0.0080] | 0.0001 | 0.0078 |
| esci-irrelevant vs random | 0.3425 | 0.3458 | +0.0033 * | [+0.0024, +0.0041] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs random | 0.3425 | 0.3406 | -0.0020 | [-0.0038, -0.0001] | 0.0371 | 0.3339 |
| random+rerank vs random | 0.3425 | 0.3947 | +0.0522 * | [+0.0481, +0.0563] | 0.0001 | 0.0078 |
| in-batch+rerank vs random | 0.3425 | 0.3947 | +0.0522 * | [+0.0481, +0.0563] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs random | 0.3425 | 0.3969 | +0.0544 * | [+0.0504, +0.0585] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.3425 | 0.3956 | +0.0531 * | [+0.0489, +0.0572] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs random | 0.3425 | 0.3976 | +0.0551 * | [+0.0509, +0.0593] | 0.0001 | 0.0078 |
| bm25-hard vs in-batch | 0.3414 | 0.3324 | -0.0089 * | [-0.0111, -0.0068] | 0.0001 | 0.0078 |
| esci-irrelevant vs in-batch | 0.3414 | 0.3458 | +0.0044 * | [+0.0036, +0.0053] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs in-batch | 0.3414 | 0.3406 | -0.0008 | [-0.0026, +0.0010] | 0.3897 | 1.0000 |
| random+rerank vs in-batch | 0.3414 | 0.3947 | +0.0533 * | [+0.0492, +0.0575] | 0.0001 | 0.0078 |
| in-batch+rerank vs in-batch | 0.3414 | 0.3947 | +0.0534 * | [+0.0493, +0.0574] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs in-batch | 0.3414 | 0.3969 | +0.0556 * | [+0.0515, +0.0597] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.3414 | 0.3956 | +0.0542 * | [+0.0501, +0.0584] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch | 0.3414 | 0.3976 | +0.0562 * | [+0.0521, +0.0605] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25-hard | 0.3324 | 0.3458 | +0.0134 * | [+0.0114, +0.0154] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25-hard | 0.3324 | 0.3406 | +0.0081 * | [+0.0072, +0.0091] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.3324 | 0.3947 | +0.0623 * | [+0.0580, +0.0666] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.3324 | 0.3947 | +0.0623 * | [+0.0581, +0.0667] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.3324 | 0.3969 | +0.0645 * | [+0.0603, +0.0688] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard | 0.3324 | 0.3956 | +0.0632 * | [+0.0589, +0.0675] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.3324 | 0.3976 | +0.0652 * | [+0.0609, +0.0695] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.3458 | 0.3406 | -0.0052 * | [-0.0069, -0.0036] | 0.0001 | 0.0078 |
| random+rerank vs esci-irrelevant | 0.3458 | 0.3947 | +0.0489 * | [+0.0448, +0.0530] | 0.0001 | 0.0078 |
| in-batch+rerank vs esci-irrelevant | 0.3458 | 0.3947 | +0.0489 * | [+0.0448, +0.0530] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.3458 | 0.3969 | +0.0511 * | [+0.0471, +0.0553] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.3458 | 0.3956 | +0.0498 * | [+0.0457, +0.0540] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.3458 | 0.3976 | +0.0518 * | [+0.0477, +0.0560] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard-filtered | 0.3406 | 0.3947 | +0.0541 * | [+0.0500, +0.0583] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard-filtered | 0.3406 | 0.3947 | +0.0542 * | [+0.0500, +0.0583] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.3406 | 0.3969 | +0.0564 * | [+0.0523, +0.0606] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.3406 | 0.3956 | +0.0550 * | [+0.0509, +0.0593] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.3406 | 0.3976 | +0.0570 * | [+0.0529, +0.0613] | 0.0001 | 0.0078 |
| in-batch+rerank vs random+rerank | 0.3947 | 0.3947 | +0.0000 | [-0.0006, +0.0006] | 0.9316 | 1.0000 |
| bm25-hard+rerank vs random+rerank | 0.3947 | 0.3969 | +0.0022 * | [+0.0008, +0.0037] | 0.0018 | 0.0306 |
| esci-irrelevant+rerank vs random+rerank | 0.3947 | 0.3956 | +0.0009 | [+0.0001, +0.0017] | 0.0214 | 0.2354 |
| bm25-hard-filtered+rerank vs random+rerank | 0.3947 | 0.3976 | +0.0029 * | [+0.0017, +0.0042] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs in-batch+rerank | 0.3947 | 0.3969 | +0.0022 * | [+0.0008, +0.0036] | 0.0020 | 0.0320 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.3947 | 0.3956 | +0.0009 | [+0.0001, +0.0017] | 0.0260 | 0.2600 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.3947 | 0.3976 | +0.0029 * | [+0.0016, +0.0041] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.3969 | 0.3956 | -0.0013 | [-0.0027, -0.0000] | 0.0517 | 0.3619 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.3969 | 0.3976 | +0.0007 | [-0.0003, +0.0016] | 0.1748 | 0.8739 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.3956 | 0.3976 | +0.0020 * | [+0.0008, +0.0032] | 0.0016 | 0.0288 |

| B vs A (recall@100) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.5815 | 0.6127 | +0.0312 * | [+0.0255, +0.0369] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs bm25 | 0.5815 | 0.6127 | +0.0312 * | [+0.0255, +0.0369] | 0.0001 | 0.0078 |
| random vs bm25 | 0.5815 | 0.6300 | +0.0485 * | [+0.0422, +0.0548] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.5815 | 0.6285 | +0.0470 * | [+0.0407, +0.0533] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.5815 | 0.6169 | +0.0355 * | [+0.0291, +0.0419] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.5815 | 0.6317 | +0.0502 * | [+0.0438, +0.0566] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.5815 | 0.6261 | +0.0446 * | [+0.0383, +0.0510] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.5815 | 0.6299 | +0.0484 * | [+0.0421, +0.0547] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.5815 | 0.6283 | +0.0468 * | [+0.0405, +0.0532] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.5815 | 0.6157 | +0.0342 * | [+0.0278, +0.0408] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.5815 | 0.6323 | +0.0508 * | [+0.0444, +0.0571] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.5815 | 0.6268 | +0.0453 * | [+0.0390, +0.0517] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.6127 | 0.6127 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| random vs zeroshot-bge-small | 0.6127 | 0.6300 | +0.0173 * | [+0.0131, +0.0215] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small | 0.6127 | 0.6285 | +0.0159 * | [+0.0117, +0.0199] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small | 0.6127 | 0.6169 | +0.0043 | [-0.0000, +0.0085] | 0.0500 | 0.5783 |
| esci-irrelevant vs zeroshot-bge-small | 0.6127 | 0.6317 | +0.0191 * | [+0.0148, +0.0233] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.6127 | 0.6261 | +0.0134 * | [+0.0092, +0.0174] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small | 0.6127 | 0.6299 | +0.0172 * | [+0.0130, +0.0215] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.6127 | 0.6283 | +0.0157 * | [+0.0114, +0.0199] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.6127 | 0.6157 | +0.0030 | [-0.0013, +0.0073] | 0.1668 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.6127 | 0.6323 | +0.0196 * | [+0.0153, +0.0238] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.6127 | 0.6268 | +0.0141 * | [+0.0099, +0.0182] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.6127 | 0.6300 | +0.0173 * | [+0.0131, +0.0215] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.6127 | 0.6285 | +0.0159 * | [+0.0117, +0.0199] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.6127 | 0.6169 | +0.0043 | [-0.0000, +0.0085] | 0.0500 | 0.5783 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.6127 | 0.6317 | +0.0191 * | [+0.0148, +0.0233] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.6127 | 0.6261 | +0.0134 * | [+0.0092, +0.0174] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.6127 | 0.6299 | +0.0172 * | [+0.0130, +0.0215] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.6127 | 0.6283 | +0.0157 * | [+0.0114, +0.0199] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.6127 | 0.6157 | +0.0030 | [-0.0013, +0.0073] | 0.1668 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.6127 | 0.6323 | +0.0196 * | [+0.0153, +0.0238] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.6127 | 0.6268 | +0.0141 * | [+0.0099, +0.0182] | 0.0001 | 0.0078 |
| in-batch vs random | 0.6300 | 0.6285 | -0.0014 * | [-0.0023, -0.0006] | 0.0004 | 0.0104 |
| bm25-hard vs random | 0.6300 | 0.6169 | -0.0130 * | [-0.0156, -0.0104] | 0.0001 | 0.0078 |
| esci-irrelevant vs random | 0.6300 | 0.6317 | +0.0018 | [+0.0005, +0.0029] | 0.0048 | 0.0912 |
| bm25-hard-filtered vs random | 0.6300 | 0.6261 | -0.0039 * | [-0.0061, -0.0016] | 0.0012 | 0.0288 |
| random+rerank vs random | 0.6300 | 0.6299 | -0.0001 | [-0.0009, +0.0007] | 0.8283 | 1.0000 |
| in-batch+rerank vs random | 0.6300 | 0.6283 | -0.0016 | [-0.0027, -0.0005] | 0.0039 | 0.0780 |
| bm25-hard+rerank vs random | 0.6300 | 0.6157 | -0.0143 * | [-0.0169, -0.0115] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.6300 | 0.6323 | +0.0023 * | [+0.0009, +0.0037] | 0.0010 | 0.0250 |
| bm25-hard-filtered+rerank vs random | 0.6300 | 0.6268 | -0.0032 | [-0.0056, -0.0007] | 0.0120 | 0.1920 |
| bm25-hard vs in-batch | 0.6285 | 0.6169 | -0.0116 * | [-0.0141, -0.0090] | 0.0001 | 0.0078 |
| esci-irrelevant vs in-batch | 0.6285 | 0.6317 | +0.0032 * | [+0.0020, +0.0044] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs in-batch | 0.6285 | 0.6261 | -0.0025 | [-0.0047, -0.0002] | 0.0315 | 0.4095 |
| random+rerank vs in-batch | 0.6285 | 0.6299 | +0.0014 | [+0.0002, +0.0025] | 0.0179 | 0.2685 |
| in-batch+rerank vs in-batch | 0.6285 | 0.6283 | -0.0002 | [-0.0009, +0.0005] | 0.6017 | 1.0000 |
| bm25-hard+rerank vs in-batch | 0.6285 | 0.6157 | -0.0128 * | [-0.0154, -0.0102] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.6285 | 0.6323 | +0.0038 * | [+0.0024, +0.0051] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch | 0.6285 | 0.6268 | -0.0017 | [-0.0041, +0.0007] | 0.1511 | 1.0000 |
| esci-irrelevant vs bm25-hard | 0.6169 | 0.6317 | +0.0148 * | [+0.0124, +0.0172] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25-hard | 0.6169 | 0.6261 | +0.0091 * | [+0.0079, +0.0104] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.6169 | 0.6299 | +0.0129 * | [+0.0101, +0.0157] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.6169 | 0.6283 | +0.0114 * | [+0.0087, +0.0141] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.6169 | 0.6157 | -0.0012 | [-0.0020, -0.0004] | 0.0022 | 0.0506 |
| esci-irrelevant+rerank vs bm25-hard | 0.6169 | 0.6323 | +0.0154 * | [+0.0128, +0.0179] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.6169 | 0.6268 | +0.0099 * | [+0.0084, +0.0114] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.6317 | 0.6261 | -0.0057 * | [-0.0078, -0.0036] | 0.0001 | 0.0078 |
| random+rerank vs esci-irrelevant | 0.6317 | 0.6299 | -0.0018 | [-0.0033, -0.0004] | 0.0101 | 0.1717 |
| in-batch+rerank vs esci-irrelevant | 0.6317 | 0.6283 | -0.0034 * | [-0.0048, -0.0019] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.6317 | 0.6157 | -0.0160 * | [-0.0186, -0.0134] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.6317 | 0.6323 | +0.0006 | [-0.0002, +0.0013] | 0.1284 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.6317 | 0.6268 | -0.0049 * | [-0.0072, -0.0026] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard-filtered | 0.6261 | 0.6299 | +0.0038 | [+0.0014, +0.0062] | 0.0022 | 0.0506 |
| in-batch+rerank vs bm25-hard-filtered | 0.6261 | 0.6283 | +0.0023 | [-0.0001, +0.0047] | 0.0667 | 0.6002 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.6261 | 0.6157 | -0.0103 * | [-0.0119, -0.0088] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.6261 | 0.6323 | +0.0063 * | [+0.0040, +0.0084] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.6261 | 0.6268 | +0.0008 | [+0.0000, +0.0015] | 0.0482 | 0.5783 |
| in-batch+rerank vs random+rerank | 0.6299 | 0.6283 | -0.0015 | [-0.0027, -0.0004] | 0.0089 | 0.1602 |
| bm25-hard+rerank vs random+rerank | 0.6299 | 0.6157 | -0.0142 * | [-0.0170, -0.0113] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random+rerank | 0.6299 | 0.6323 | +0.0024 | [+0.0008, +0.0040] | 0.0022 | 0.0506 |
| bm25-hard-filtered+rerank vs random+rerank | 0.6299 | 0.6268 | -0.0031 | [-0.0056, -0.0005] | 0.0197 | 0.2758 |
| bm25-hard+rerank vs in-batch+rerank | 0.6283 | 0.6157 | -0.0126 * | [-0.0154, -0.0098] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.6283 | 0.6323 | +0.0040 * | [+0.0024, +0.0055] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.6283 | 0.6268 | -0.0015 | [-0.0040, +0.0010] | 0.2335 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.6157 | 0.6323 | +0.0166 * | [+0.0140, +0.0192] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.6157 | 0.6268 | +0.0111 * | [+0.0094, +0.0128] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.6323 | 0.6268 | -0.0055 * | [-0.0078, -0.0031] | 0.0001 | 0.0078 |

| B vs A (recall@500) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.7389 | 0.7735 | +0.0346 * | [+0.0295, +0.0397] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs bm25 | 0.7389 | 0.7735 | +0.0346 * | [+0.0295, +0.0397] | 0.0001 | 0.0078 |
| random vs bm25 | 0.7389 | 0.7958 | +0.0569 * | [+0.0514, +0.0625] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.7389 | 0.7944 | +0.0556 * | [+0.0500, +0.0612] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.7389 | 0.7872 | +0.0484 * | [+0.0426, +0.0541] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.7389 | 0.7948 | +0.0560 * | [+0.0504, +0.0616] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.7389 | 0.7922 | +0.0533 * | [+0.0477, +0.0590] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.7389 | 0.7954 | +0.0565 * | [+0.0509, +0.0621] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.7389 | 0.7937 | +0.0548 * | [+0.0492, +0.0604] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.7389 | 0.7866 | +0.0477 * | [+0.0420, +0.0535] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.7389 | 0.7948 | +0.0559 * | [+0.0503, +0.0615] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.7389 | 0.7922 | +0.0534 * | [+0.0477, +0.0591] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.7735 | 0.7735 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| random vs zeroshot-bge-small | 0.7735 | 0.7958 | +0.0223 * | [+0.0188, +0.0258] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small | 0.7735 | 0.7944 | +0.0209 * | [+0.0175, +0.0245] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small | 0.7735 | 0.7872 | +0.0138 * | [+0.0101, +0.0174] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small | 0.7735 | 0.7948 | +0.0214 * | [+0.0179, +0.0249] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.7735 | 0.7922 | +0.0187 * | [+0.0152, +0.0223] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small | 0.7735 | 0.7954 | +0.0219 * | [+0.0184, +0.0254] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.7735 | 0.7937 | +0.0202 * | [+0.0166, +0.0237] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.7735 | 0.7866 | +0.0131 * | [+0.0094, +0.0168] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.7735 | 0.7948 | +0.0213 * | [+0.0178, +0.0248] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.7735 | 0.7922 | +0.0188 * | [+0.0152, +0.0224] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.7735 | 0.7958 | +0.0223 * | [+0.0188, +0.0258] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.7735 | 0.7944 | +0.0209 * | [+0.0175, +0.0245] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.7735 | 0.7872 | +0.0138 * | [+0.0101, +0.0174] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.7735 | 0.7948 | +0.0214 * | [+0.0179, +0.0249] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.7735 | 0.7922 | +0.0187 * | [+0.0152, +0.0223] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.7735 | 0.7954 | +0.0219 * | [+0.0184, +0.0254] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.7735 | 0.7937 | +0.0202 * | [+0.0166, +0.0237] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.7735 | 0.7866 | +0.0131 * | [+0.0094, +0.0168] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.7735 | 0.7948 | +0.0213 * | [+0.0178, +0.0248] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.7735 | 0.7922 | +0.0188 * | [+0.0152, +0.0224] | 0.0001 | 0.0078 |
| in-batch vs random | 0.7958 | 0.7944 | -0.0014 * | [-0.0021, -0.0007] | 0.0002 | 0.0078 |
| bm25-hard vs random | 0.7958 | 0.7872 | -0.0085 * | [-0.0107, -0.0063] | 0.0001 | 0.0078 |
| esci-irrelevant vs random | 0.7958 | 0.7948 | -0.0009 | [-0.0019, +0.0000] | 0.0547 | 0.7110 |
| bm25-hard-filtered vs random | 0.7958 | 0.7922 | -0.0036 * | [-0.0055, -0.0017] | 0.0003 | 0.0081 |
| random+rerank vs random | 0.7958 | 0.7954 | -0.0004 | [-0.0010, +0.0002] | 0.1747 | 1.0000 |
| in-batch+rerank vs random | 0.7958 | 0.7937 | -0.0021 * | [-0.0031, -0.0012] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs random | 0.7958 | 0.7866 | -0.0092 * | [-0.0114, -0.0069] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.7958 | 0.7948 | -0.0010 | [-0.0022, +0.0001] | 0.0829 | 0.9947 |
| bm25-hard-filtered+rerank vs random | 0.7958 | 0.7922 | -0.0036 * | [-0.0055, -0.0016] | 0.0005 | 0.0130 |
| bm25-hard vs in-batch | 0.7944 | 0.7872 | -0.0072 * | [-0.0093, -0.0050] | 0.0001 | 0.0078 |
| esci-irrelevant vs in-batch | 0.7944 | 0.7948 | +0.0004 | [-0.0006, +0.0014] | 0.4120 | 1.0000 |
| bm25-hard-filtered vs in-batch | 0.7944 | 0.7922 | -0.0022 | [-0.0041, -0.0003] | 0.0184 | 0.3312 |
| random+rerank vs in-batch | 0.7944 | 0.7954 | +0.0009 | [+0.0001, +0.0018] | 0.0317 | 0.5071 |
| in-batch+rerank vs in-batch | 0.7944 | 0.7937 | -0.0008 | [-0.0014, -0.0001] | 0.0148 | 0.2812 |
| bm25-hard+rerank vs in-batch | 0.7944 | 0.7866 | -0.0078 * | [-0.0100, -0.0056] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.7944 | 0.7948 | +0.0003 | [-0.0009, +0.0015] | 0.5752 | 1.0000 |
| bm25-hard-filtered+rerank vs in-batch | 0.7944 | 0.7922 | -0.0022 | [-0.0041, -0.0002] | 0.0266 | 0.4522 |
| esci-irrelevant vs bm25-hard | 0.7872 | 0.7948 | +0.0076 * | [+0.0056, +0.0096] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25-hard | 0.7872 | 0.7922 | +0.0050 * | [+0.0039, +0.0060] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.7872 | 0.7954 | +0.0081 * | [+0.0058, +0.0104] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.7872 | 0.7937 | +0.0064 * | [+0.0041, +0.0086] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.7872 | 0.7866 | -0.0006 | [-0.0013, -0.0001] | 0.0394 | 0.5909 |
| esci-irrelevant+rerank vs bm25-hard | 0.7872 | 0.7948 | +0.0075 * | [+0.0054, +0.0096] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.7872 | 0.7922 | +0.0050 * | [+0.0038, +0.0062] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.7948 | 0.7922 | -0.0026 | [-0.0044, -0.0009] | 0.0036 | 0.0828 |
| random+rerank vs esci-irrelevant | 0.7948 | 0.7954 | +0.0005 | [-0.0005, +0.0016] | 0.3584 | 1.0000 |
| in-batch+rerank vs esci-irrelevant | 0.7948 | 0.7937 | -0.0012 | [-0.0024, +0.0000] | 0.0503 | 0.7041 |
| bm25-hard+rerank vs esci-irrelevant | 0.7948 | 0.7866 | -0.0083 * | [-0.0103, -0.0062] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.7948 | 0.7948 | -0.0001 | [-0.0007, +0.0006] | 0.8236 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.7948 | 0.7922 | -0.0026 | [-0.0045, -0.0007] | 0.0069 | 0.1518 |
| random+rerank vs bm25-hard-filtered | 0.7922 | 0.7954 | +0.0032 * | [+0.0012, +0.0051] | 0.0015 | 0.0375 |
| in-batch+rerank vs bm25-hard-filtered | 0.7922 | 0.7937 | +0.0014 | [-0.0006, +0.0034] | 0.1642 | 1.0000 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.7922 | 0.7866 | -0.0056 * | [-0.0069, -0.0044] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.7922 | 0.7948 | +0.0026 | [+0.0007, +0.0045] | 0.0079 | 0.1659 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.7922 | 0.7922 | +0.0000 | [-0.0006, +0.0006] | 0.9150 | 1.0000 |
| in-batch+rerank vs random+rerank | 0.7954 | 0.7937 | -0.0017 * | [-0.0027, -0.0008] | 0.0002 | 0.0078 |
| bm25-hard+rerank vs random+rerank | 0.7954 | 0.7866 | -0.0088 * | [-0.0111, -0.0064] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random+rerank | 0.7954 | 0.7948 | -0.0006 | [-0.0018, +0.0006] | 0.3356 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.7954 | 0.7922 | -0.0031 | [-0.0052, -0.0011] | 0.0029 | 0.0696 |
| bm25-hard+rerank vs in-batch+rerank | 0.7937 | 0.7866 | -0.0071 * | [-0.0093, -0.0047] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.7937 | 0.7948 | +0.0011 | [-0.0002, +0.0024] | 0.0871 | 0.9947 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.7937 | 0.7922 | -0.0014 | [-0.0034, +0.0006] | 0.1795 | 1.0000 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.7866 | 0.7948 | +0.0082 * | [+0.0059, +0.0104] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.7866 | 0.7922 | +0.0056 * | [+0.0044, +0.0070] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.7948 | 0.7922 | -0.0025 | [-0.0045, -0.0005] | 0.0125 | 0.2500 |

| B vs A (mrr@10) | A | B | B − A | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|
| zeroshot-bge-small vs bm25 | 0.4622 | 0.4942 | +0.0320 * | [+0.0238, +0.0402] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs bm25 | 0.4622 | 0.5658 | +0.1036 * | [+0.0961, +0.1111] | 0.0001 | 0.0078 |
| random vs bm25 | 0.4622 | 0.4981 | +0.0358 * | [+0.0270, +0.0447] | 0.0001 | 0.0078 |
| in-batch vs bm25 | 0.4622 | 0.4956 | +0.0333 * | [+0.0246, +0.0421] | 0.0001 | 0.0078 |
| bm25-hard vs bm25 | 0.4622 | 0.4837 | +0.0215 * | [+0.0123, +0.0305] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25 | 0.4622 | 0.5028 | +0.0405 * | [+0.0317, +0.0493] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25 | 0.4622 | 0.4949 | +0.0326 * | [+0.0236, +0.0415] | 0.0001 | 0.0078 |
| random+rerank vs bm25 | 0.4622 | 0.5663 | +0.1041 * | [+0.0962, +0.1118] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25 | 0.4622 | 0.5653 | +0.1030 * | [+0.0952, +0.1107] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25 | 0.4622 | 0.5674 | +0.1052 * | [+0.0973, +0.1130] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25 | 0.4622 | 0.5661 | +0.1039 * | [+0.0960, +0.1116] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25 | 0.4622 | 0.5676 | +0.1054 * | [+0.0975, +0.1132] | 0.0001 | 0.0078 |
| zeroshot-bge-small+rerank vs zeroshot-bge-small | 0.4942 | 0.5658 | +0.0716 * | [+0.0644, +0.0788] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small | 0.4942 | 0.4981 | +0.0038 | [-0.0027, +0.0104] | 0.2486 | 1.0000 |
| in-batch vs zeroshot-bge-small | 0.4942 | 0.4956 | +0.0013 | [-0.0051, +0.0078] | 0.6830 | 1.0000 |
| bm25-hard vs zeroshot-bge-small | 0.4942 | 0.4837 | -0.0105 | [-0.0176, -0.0034] | 0.0032 | 0.0704 |
| esci-irrelevant vs zeroshot-bge-small | 0.4942 | 0.5028 | +0.0085 | [+0.0020, +0.0151] | 0.0097 | 0.2037 |
| bm25-hard-filtered vs zeroshot-bge-small | 0.4942 | 0.4949 | +0.0006 | [-0.0062, +0.0074] | 0.8520 | 1.0000 |
| random+rerank vs zeroshot-bge-small | 0.4942 | 0.5663 | +0.0721 * | [+0.0649, +0.0793] | 0.0001 | 0.0078 |
| in-batch+rerank vs zeroshot-bge-small | 0.4942 | 0.5653 | +0.0710 * | [+0.0637, +0.0784] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs zeroshot-bge-small | 0.4942 | 0.5674 | +0.0732 * | [+0.0660, +0.0805] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs zeroshot-bge-small | 0.4942 | 0.5661 | +0.0718 * | [+0.0646, +0.0792] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small | 0.4942 | 0.5676 | +0.0733 * | [+0.0661, +0.0805] | 0.0001 | 0.0078 |
| random vs zeroshot-bge-small+rerank | 0.5658 | 0.4981 | -0.0678 * | [-0.0755, -0.0599] | 0.0001 | 0.0078 |
| in-batch vs zeroshot-bge-small+rerank | 0.5658 | 0.4956 | -0.0703 * | [-0.0780, -0.0624] | 0.0001 | 0.0078 |
| bm25-hard vs zeroshot-bge-small+rerank | 0.5658 | 0.4837 | -0.0821 * | [-0.0901, -0.0741] | 0.0001 | 0.0078 |
| esci-irrelevant vs zeroshot-bge-small+rerank | 0.5658 | 0.5028 | -0.0631 * | [-0.0707, -0.0553] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs zeroshot-bge-small+rerank | 0.5658 | 0.4949 | -0.0710 * | [-0.0787, -0.0631] | 0.0001 | 0.0078 |
| random+rerank vs zeroshot-bge-small+rerank | 0.5658 | 0.5663 | +0.0004 | [-0.0027, +0.0037] | 0.7793 | 1.0000 |
| in-batch+rerank vs zeroshot-bge-small+rerank | 0.5658 | 0.5653 | -0.0006 | [-0.0038, +0.0026] | 0.7243 | 1.0000 |
| bm25-hard+rerank vs zeroshot-bge-small+rerank | 0.5658 | 0.5674 | +0.0016 | [-0.0020, +0.0052] | 0.3783 | 1.0000 |
| esci-irrelevant+rerank vs zeroshot-bge-small+rerank | 0.5658 | 0.5661 | +0.0002 | [-0.0029, +0.0035] | 0.8819 | 1.0000 |
| bm25-hard-filtered+rerank vs zeroshot-bge-small+rerank | 0.5658 | 0.5676 | +0.0017 | [-0.0016, +0.0051] | 0.3085 | 1.0000 |
| in-batch vs random | 0.4981 | 0.4956 | -0.0025 * | [-0.0039, -0.0011] | 0.0004 | 0.0092 |
| bm25-hard vs random | 0.4981 | 0.4837 | -0.0144 * | [-0.0193, -0.0097] | 0.0001 | 0.0078 |
| esci-irrelevant vs random | 0.4981 | 0.5028 | +0.0047 * | [+0.0026, +0.0068] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs random | 0.4981 | 0.4949 | -0.0032 | [-0.0074, +0.0007] | 0.1267 | 1.0000 |
| random+rerank vs random | 0.4981 | 0.5663 | +0.0682 * | [+0.0606, +0.0759] | 0.0001 | 0.0078 |
| in-batch+rerank vs random | 0.4981 | 0.5653 | +0.0672 * | [+0.0595, +0.0748] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs random | 0.4981 | 0.5674 | +0.0694 * | [+0.0618, +0.0769] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs random | 0.4981 | 0.5661 | +0.0680 * | [+0.0604, +0.0756] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs random | 0.4981 | 0.5676 | +0.0695 * | [+0.0618, +0.0771] | 0.0001 | 0.0078 |
| bm25-hard vs in-batch | 0.4956 | 0.4837 | -0.0119 * | [-0.0166, -0.0073] | 0.0001 | 0.0078 |
| esci-irrelevant vs in-batch | 0.4956 | 0.5028 | +0.0072 * | [+0.0051, +0.0093] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs in-batch | 0.4956 | 0.4949 | -0.0007 | [-0.0048, +0.0032] | 0.7319 | 1.0000 |
| random+rerank vs in-batch | 0.4956 | 0.5663 | +0.0707 * | [+0.0632, +0.0783] | 0.0001 | 0.0078 |
| in-batch+rerank vs in-batch | 0.4956 | 0.5653 | +0.0697 * | [+0.0620, +0.0773] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs in-batch | 0.4956 | 0.5674 | +0.0719 * | [+0.0644, +0.0794] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs in-batch | 0.4956 | 0.5661 | +0.0705 * | [+0.0629, +0.0780] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs in-batch | 0.4956 | 0.5676 | +0.0720 * | [+0.0644, +0.0796] | 0.0001 | 0.0078 |
| esci-irrelevant vs bm25-hard | 0.4837 | 0.5028 | +0.0191 * | [+0.0147, +0.0236] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs bm25-hard | 0.4837 | 0.4949 | +0.0112 * | [+0.0089, +0.0135] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard | 0.4837 | 0.5663 | +0.0826 * | [+0.0748, +0.0905] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard | 0.4837 | 0.5653 | +0.0816 * | [+0.0737, +0.0894] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard | 0.4837 | 0.5674 | +0.0837 * | [+0.0758, +0.0916] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard | 0.4837 | 0.5661 | +0.0824 * | [+0.0746, +0.0903] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard | 0.4837 | 0.5676 | +0.0839 * | [+0.0760, +0.0918] | 0.0001 | 0.0078 |
| bm25-hard-filtered vs esci-irrelevant | 0.5028 | 0.4949 | -0.0079 * | [-0.0118, -0.0042] | 0.0002 | 0.0078 |
| random+rerank vs esci-irrelevant | 0.5028 | 0.5663 | +0.0635 * | [+0.0560, +0.0711] | 0.0001 | 0.0078 |
| in-batch+rerank vs esci-irrelevant | 0.5028 | 0.5653 | +0.0625 * | [+0.0550, +0.0701] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs esci-irrelevant | 0.5028 | 0.5674 | +0.0647 * | [+0.0572, +0.0722] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs esci-irrelevant | 0.5028 | 0.5661 | +0.0633 * | [+0.0557, +0.0709] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs esci-irrelevant | 0.5028 | 0.5676 | +0.0648 * | [+0.0574, +0.0723] | 0.0001 | 0.0078 |
| random+rerank vs bm25-hard-filtered | 0.4949 | 0.5663 | +0.0714 * | [+0.0636, +0.0792] | 0.0001 | 0.0078 |
| in-batch+rerank vs bm25-hard-filtered | 0.4949 | 0.5653 | +0.0704 * | [+0.0627, +0.0781] | 0.0001 | 0.0078 |
| bm25-hard+rerank vs bm25-hard-filtered | 0.4949 | 0.5674 | +0.0726 * | [+0.0650, +0.0803] | 0.0001 | 0.0078 |
| esci-irrelevant+rerank vs bm25-hard-filtered | 0.4949 | 0.5661 | +0.0712 * | [+0.0634, +0.0789] | 0.0001 | 0.0078 |
| bm25-hard-filtered+rerank vs bm25-hard-filtered | 0.4949 | 0.5676 | +0.0727 * | [+0.0649, +0.0805] | 0.0001 | 0.0078 |
| in-batch+rerank vs random+rerank | 0.5663 | 0.5653 | -0.0010 | [-0.0023, +0.0001] | 0.0907 | 1.0000 |
| bm25-hard+rerank vs random+rerank | 0.5663 | 0.5674 | +0.0012 | [-0.0014, +0.0038] | 0.3785 | 1.0000 |
| esci-irrelevant+rerank vs random+rerank | 0.5663 | 0.5661 | -0.0002 | [-0.0016, +0.0012] | 0.7801 | 1.0000 |
| bm25-hard-filtered+rerank vs random+rerank | 0.5663 | 0.5676 | +0.0013 | [-0.0010, +0.0036] | 0.2627 | 1.0000 |
| bm25-hard+rerank vs in-batch+rerank | 0.5653 | 0.5674 | +0.0022 | [-0.0004, +0.0049] | 0.1009 | 1.0000 |
| esci-irrelevant+rerank vs in-batch+rerank | 0.5653 | 0.5661 | +0.0008 | [-0.0006, +0.0022] | 0.2622 | 1.0000 |
| bm25-hard-filtered+rerank vs in-batch+rerank | 0.5653 | 0.5676 | +0.0023 | [+0.0001, +0.0047] | 0.0465 | 0.9299 |
| esci-irrelevant+rerank vs bm25-hard+rerank | 0.5674 | 0.5661 | -0.0014 | [-0.0039, +0.0011] | 0.2830 | 1.0000 |
| bm25-hard-filtered+rerank vs bm25-hard+rerank | 0.5674 | 0.5676 | +0.0001 | [-0.0016, +0.0019] | 0.8740 | 1.0000 |
| bm25-hard-filtered+rerank vs esci-irrelevant+rerank | 0.5661 | 0.5676 | +0.0015 | [-0.0006, +0.0036] | 0.1615 | 1.0000 |

`*` Holm-adjusted p < 0.05 (paired randomisation test).
