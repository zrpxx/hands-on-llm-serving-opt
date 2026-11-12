# LLM Serving 实战教程

<header class="hp-hero">
  <p class="hp-kicker">一份自学教程，跟着《Hands-On LLM Serving and Optimization》一路写下来</p>
  <div class="hp-hero-head">
    <h1 class="hp-title">LLM Serving<br />实战教程</h1>
    <p class="hp-lede">从一次前向计算讲起，一直讲到一个能上线的推理服务。先把显存和带宽这两笔账算明白，再动手写连续批处理和分页 KV Cache，最后拿 2026 年的生产系统来对照。</p>
  </div>
  <div class="llm-widget" data-widget="request-trace"></div>
  <div class="hp-start">
    <div class="hp-actions">
      <a class="hp-btn" data-resume href="#/stage0/01-serving-landscape">从 0.1 开始</a>
      <a href="#/guide/roadmap">学习路线</a>
      <a href="#/stage1/project1-walkthrough">项目 1 分步指南</a>
    </div>
    <p class="hp-scope">51 节正文，48 个交互组件，204 道自测题，4 个代码项目，外加 1 个毕业项目。手边只有 CPU，也能从头学到尾。</p>
  </div>
</header>

<section class="hp-section">
  <h2 class="hp-h2">两笔账</h2>
  <p class="hp-section-note">推理优化的招数很多，说到底都在算这两笔账。第 0 部分先把账算清楚，往后每学一项技术，都能回到其中一条式子上。</p>
  <div class="hp-ledgers">
    <div class="hp-ledger">
      <div class="hp-eq">$m_{\text{KV}} = 2 L n_{kv} d_h B$</div>
      <h3>显存账本</h3>
      <p>除了权重，KV Cache 还会随着生成越涨越大。一张卡能同时服务多少请求，就看它。<strong>量化</strong>压的是每个元素的字节数 $B$，<strong>GQA 与 MLA</strong> 减的是头数和维度，<strong>PagedAttention</strong> 不再让预留的空间白白占着显存，<strong>前缀缓存与分层卸载</strong>把算过的 KV 拿来再用。</p>
    </div>
    <div class="hp-ledger">
      <div class="hp-eq">$I = \text{FLOPs} / \text{Bytes}$</div>
      <h3>算术强度与 Roofline</h3>
      <p>每读一个字节能做多少次运算，决定了瓶颈是算力还是带宽。<strong>连续批处理</strong>让多个请求合用同一次权重读取，<strong>FlashAttention 与算子融合</strong>让数据少跑几趟显存，<strong>投机解码</strong>一次前向验证好几个 token，<strong>PD 分离与 AFD</strong> 把瓶颈不同的计算拆到不同的卡上。</p>
    </div>
  </div>
</section>

<section class="hp-section">
  <h2 class="hp-h2">每一节怎样学</h2>
  <ol class="hp-steps">
    <li>
      <h3>先手算</h3>
      <p>每个公式都拿 Qwen3-8B、DeepSeek-V3 和 A100、H100 的真实参数代进去算一遍。原书算错的数字，在原处单独勘误。</p>
    </li>
    <li>
      <h3>用组件验证</h3>
      <p>拖一拖参数，或者一步一步往下走。显存账本、Roofline 拐点、批处理时间线、分页块分配、GPTQ 误差补偿、集群路由，都能亲眼看着它变。</p>
    </li>
    <li>
      <h3>读小结</h3>
      <p>每节末尾有三四条结论。先别急着看，试着自己把要点讲一遍，再回头对照。</p>
    </li>
    <li>
      <h3>做自测</h3>
      <p>每节三四道题，错误选项都是照着常见的误解出的。答题记录和阅读进度存在本地浏览器里。</p>
    </li>
    <li>
      <h3>写代码</h3>
      <p>每一部分用一个代码项目收尾。核心代码和单元测试在 CPU 上就能做完，每一步都有单独的测试，提示由浅入深。</p>
    </li>
  </ol>
</section>

<section class="hp-section" id="course-map">
  <h2 class="hp-h2">课程地图</h2>
  <div class="llm-widget" data-widget="course-map"></div>
</section>

<section class="hp-section">
  <h2 class="hp-h2">实战项目</h2>
  <p class="hp-section-note">先在 CPU 上把单元测试全部跑通，把数据结构和边界条件弄明白；等手头有了 GPU，再跑压测脚本，看性能曲线对不对得上。</p>
  <div class="hp-projects">
    <a class="hp-proj" href="#/stage1/project-miniserve">
      <span class="hp-proj-idx">项目 1</span>
      <span class="hp-proj-body">
        <span class="hp-proj-name">MiniServe 推理引擎</span>
        <span class="hp-proj-desc">一千行左右的 PyTorch 加 FastAPI，写出一个完整的推理服务：块分配器、连续批处理、chunked prefill、重算式抢占、展平输入、分页的 GQA 注意力。贪心解码的输出和 Hugging Face 逐 token 一致。</span>
      </span>
      <span class="hp-proj-meta"><code>code/project1</code><span>CPU 测试，GPU 压测</span></span>
    </a>
    <a class="hp-proj" href="#/stage2/project-quant-arena">
      <span class="hp-proj-idx">项目 2</span>
      <span class="hp-proj-body">
        <span class="hp-proj-name">Quant Arena 量化竞技场</span>
        <span class="hp-proj-desc">从零写出整数量化和 FP8、GPTQ 的逐列误差补偿、AWQ 的缩放搜索、SmoothQuant、KV 的分轴量化，然后在一个结构和 Qwen3 相同的小模型上比困惑度。</span>
      </span>
      <span class="hp-proj-meta"><code>code/project2</code><span>CPU</span></span>
    </a>
    <a class="hp-proj" href="#/stage3/project-kernel-forge">
      <span class="hp-proj-idx">项目 3</span>
      <span class="hp-proj-body">
        <span class="hp-proj-name">Kernel Forge 算子与投机解码</span>
        <span class="hp-proj-desc">用 Triton 写融合的 RMSNorm 和 SwiGLU、在线 softmax、带因果掩码和 GQA 的 FlashAttention 前向、分页的 decode 注意力；再写出投机解码的拒绝采样和 n-gram 起草。</span>
      </span>
      <span class="hp-proj-meta"><code>code/project3</code><span>CPU 解释器，GPU 测速</span></span>
    </a>
    <a class="hp-proj" href="#/stage4/project-cluster-commander">
      <span class="hp-proj-idx">项目 4</span>
      <span class="hp-proj-body">
        <span class="hp-proj-name">Cluster Commander 集群模拟</span>
        <span class="hp-proj-desc">一个推理集群的离散事件模拟器：引用计数加 LRU 的前缀缓存，四种路由策略，PD 分离和逐层 KV 传输，最后按 SLO 算 goodput。</span>
      </span>
      <span class="hp-proj-meta"><code>code/project4</code><span>CPU，仅标准库</span></span>
    </a>
    <a class="hp-proj" href="#/final/graduation">
      <span class="hp-proj-idx">毕业项目</span>
      <span class="hp-proj-body">
        <span class="hp-proj-name">为一个业务设计推理服务</span>
        <span class="hp-proj-desc">从知识库问答、长文档分析、Agent 编程助手里挑一个场景，先手算，再用模拟器搜索，最后实测，拿出一套既满足 TTFT、TPOT 目标、成本又最低的部署方案。</span>
      </span>
      <span class="hp-proj-meta"><code>code/graduation</code><span>CPU 规划，GPU 验证</span></span>
    </a>
  </div>
</section>

<section class="hp-section hp-foot">
  <div class="hp-foot-col">
    <h2 class="hp-h2">开始之前</h2>
    <p>会写 Python 的类和函数，知道张量的形状，会算矩阵乘法，第 0、1 部分就读得下来。第 2、3 部分有几处推导要用到矩阵求逆和概率，都标明了第一遍可以跳过。至于异步编程、GPU 体系结构、分布式通信，用到的时候会从头讲。</p>
    <dl class="hp-specs">
      <dt>只有 CPU</dt>
      <dd>所有交互组件、估算和模拟脚本都能跑，项目 1～4 的开发和测试也够用。</dd>
      <dt>一张 24～80 GB 的显卡</dt>
      <dd>用来做 vLLM、SGLang 的对照实验，给真实模型做量化评测，测 Triton 算子的速度。按小时租云 GPU 就行，配置见<a href="#/guide/lab-setup">实验环境</a>。</dd>
      <dt>两个 Triton</dt>
      <dd>原书里的 Triton 多半指 NVIDIA Triton Inference Server，那是一个服务框架；第 3 部分写算子用的是 OpenAI 的 Triton 语言。两者只是重名。</dd>
      <dt>书外内容</dt>
      <dd>标了「书外」的章节和段落不在原书里，是根据论文、框架源码和官方文档整理的。</dd>
      <dt>术语提示</dt>
      <dd>正文里带虚线下划线的术语，鼠标悬停或点一下，会弹出一句话的解释；完整的列表在<a href="#/appendix/glossary">术语表</a>。</dd>
    </dl>
  </div>
  <div class="hp-foot-col">
    <h2 class="hp-h2">在本地运行</h2>
    <p>前端依赖（Docsify、KaTeX、Mermaid、Prism）都放在仓库里，不用连外部 CDN。</p>
    <pre><code class="lang-bash">git clone https://github.com/zrpxx/hands-on-llm-serving-opt.git
cd hands-on-llm-serving-opt
python3 -m http.server 3000    # 浏览器打开 http://localhost:3000
# 顺手跑一个估算脚本，再跑项目 1 参考实现的测试
python3 code/stage0/estimate_memory.py code/stage0/configs/qwen3-8b.json
python3 code/project1/tools/make_tiny_model.py --out /tmp/tiny
MINISERVE_IMPL=solution python3 -m pytest -q code/project1/tests</code></pre>
  </div>
</section>
