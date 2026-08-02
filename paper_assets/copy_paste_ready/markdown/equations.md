# COPY-PASTE READY MARKDOWN EQUATIONS

1. KV Cache Scale:
$$M_{\text{KV}} = 2 \cdot b \cdot l \cdot h \cdot d_{\text{head}} \cdot p$$

2. Utility Score:
$$U(B_i) = w_{\text{attn}} \cdot S_{\text{attn}}(B_i) + w_{\text{recency}} \cdot \frac{1}{1 + \Delta t_i} + w_{\text{freq}} \cdot \log(1 + f_i) + w_{\text{prefix}} \cdot \mathbf{1}_{\text{prefix}}(B_i)$$
where $S_{\text{attn}}(B_i) = \text{mean}\left(\text{softmax}\left(\frac{Q \cdot K_i^T}{\sqrt{d_{\text{head}}}}\right)\right)$

3. Swap Latency:
$$L_{\text{swap}} = \tau_{\text{end}} - \tau_{\text{start}}$$

4. Cache Hit Ratio:
$$\text{Hit\_Ratio} = \left(\frac{N_{\text{hits}}}{N_{\text{hits}} + N_{\text{misses}}}\right) \cdot 100$$
