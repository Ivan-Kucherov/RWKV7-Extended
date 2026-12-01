// =============================================================================
// RWKV-EXTENDED WEB STUDIO CLIENT JAVASCRIPT (С ПОДДЕРЖКОЙ KATEX, ПЛАВНОЙ ПЕЧАТИ И ФАЗ)
// =============================================================================

class RWKVStudioApp {
  constructor() {
    this.currentSessionId = null;
    this.sessions = [];
    this.isGenerating = false;
    this.abortController = null;

    // DOM элементы
    this.sessionsContainer = document.getElementById("sessions-container");
    this.sessionsCount = document.getElementById("sessions-count");
    this.messagesContainer = document.getElementById("messages-container");
    this.currentChatTitle = document.getElementById("current-chat-title");
    this.userInput = document.getElementById("user-input");
    this.btnSend = document.getElementById("btn-send");
    this.btnStop = document.getElementById("btn-stop");
    this.btnNewSession = document.getElementById("btn-new-session");
    this.btnClearChat = document.getElementById("btn-clear-chat");
    this.btnToggleSettings = document.getElementById("btn-toggle-settings");
    this.btnCloseSettings = document.getElementById("btn-close-settings");
    this.settingsSidebar = document.getElementById("settings-sidebar");
    this.modeBadge = document.getElementById("mode-badge");

    // Индикаторы статуса и фазы
    this.genStatusBadge = document.getElementById("gen-status-badge");
    this.genStatusText = document.getElementById("gen-status-text");

    // Элементы гиперпараметров
    this.gateSlider = document.getElementById("gate-slider");
    this.gateVal = document.getElementById("gate-val");
    this.bankToggle = document.getElementById("bank-toggle");
    this.memoryToggle = document.getElementById("memory-toggle");
    this.chunkHighlightToggle = document.getElementById("chunk-highlight-toggle");
    this.reasoningToggle = document.getElementById("reasoning-toggle");
    this.bankDeviceSelect = document.getElementById("bank-device-select");
    this.tempSlider = document.getElementById("temp-slider");
    this.tempVal = document.getElementById("temp-val");
    this.toppSlider = document.getElementById("topp-slider");
    this.toppVal = document.getElementById("topp-val");
    this.presSlider = document.getElementById("pres-slider");
    this.presVal = document.getElementById("pres-val");
    this.maxTokensSlider = document.getElementById("max-tokens-slider");
    this.maxTokensVal = document.getElementById("max-tokens-val");
    this.gatesBarsContainer = document.getElementById("gates-bars-container");

    // Телеметрия
    this.vramVal = document.getElementById("vram-val");
    this.ramVal = document.getElementById("ram-val");
    this.footerTps = document.getElementById("footer-tps");
    this.footerGate = document.getElementById("footer-gate");

    this.init();
  }

  async init() {
    this.initGateBars();
    this.bindEvents();
    await this.fetchStatus();
    await this.fetchSessions();
    this.startTelemetryLoop();
  }

  initGateBars() {
    this.gatesBarsContainer.innerHTML = "";
    for (let i = 0; i < 24; i++) {
      const col = document.createElement("div");
      col.className = "gate-col";
      col.id = `gate-col-${i}`;
      col.style.height = "6px";
      col.title = `Слой ${i}`;
      this.gatesBarsContainer.appendChild(col);
    }
  }

  bindEvents() {
    // Ввод сообщения
    this.btnSend.addEventListener("click", () => this.handleSendMessage());
    if (this.btnStop) {
      this.btnStop.addEventListener("click", () => this.handleStopGeneration());
    }
    this.userInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        this.handleSendMessage();
      }
    });

    // Авто-высота textarea
    this.userInput.addEventListener("input", () => {
      this.userInput.style.height = "auto";
      this.userInput.style.height = `${Math.min(this.userInput.scrollHeight, 160)}px`;
    });

    // Новая сессия / очистка
    this.btnNewSession.addEventListener("click", () => this.createNewSession());
    this.btnClearChat.addEventListener("click", () => this.clearCurrentChat());

    // Боковая панель настроек
    this.btnToggleSettings.addEventListener("click", () => {
      this.settingsSidebar.classList.toggle("open");
    });
    this.btnCloseSettings.addEventListener("click", () => {
      this.settingsSidebar.classList.remove("open");
    });

    // Изменение параметров (слайдеры)
    this.gateSlider.addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      this.gateVal.innerText = `${val.toFixed(2)}x`;
      this.footerGate.innerText = `Гейт памяти: x${val.toFixed(2)}`;
      this.updateConfig({ gate_multiplier: val });
    });

    this.tempSlider.addEventListener("input", (e) => {
      this.tempVal.innerText = parseFloat(e.target.value).toFixed(2);
    });

    this.toppSlider.addEventListener("input", (e) => {
      this.toppVal.innerText = parseFloat(e.target.value).toFixed(2);
    });

    this.presSlider.addEventListener("input", (e) => {
      this.presVal.innerText = parseFloat(e.target.value).toFixed(2);
    });

    this.maxTokensSlider.addEventListener("input", (e) => {
      this.maxTokensVal.innerText = e.target.value;
    });

    this.bankToggle.addEventListener("change", (e) => {
      this.updateConfig({ enable_knowledge_bank: e.target.checked });
    });

    if (this.memoryToggle) {
      this.memoryToggle.addEventListener("change", (e) => {
        this.updateConfig({ enable_memory_bus: e.target.checked });
      });
    }

    if (this.chunkHighlightToggle) {
      this.chunkHighlightToggle.addEventListener("change", (e) => {
        if (e.target.checked) {
          this.messagesContainer.classList.add("highlight-chunks-enabled");
        } else {
          this.messagesContainer.classList.remove("highlight-chunks-enabled");
        }
      });
    }

    this.bankDeviceSelect.addEventListener("change", (e) => {
      this.updateConfig({ knowledge_bank_device: e.target.value });
    });
  }

  // ===========================================================================
  // РЕНДЕРИНГ МАРКДАУНА И МАТЕМАТИЧЕСКИХ ФОРМУЛ KATEX (С ЗАЩИТОЙ ОТ MARKED)
  // ===========================================================================
  renderFormattedContent(element, rawText, isStreaming = false) {
    if (!element) return;

    const mathBlocks = [];
    let protectedText = rawText;

    // 1. Защищаем выключные и инлайн формулы до парсинга Markdown
    const mathRegex = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^$\n]+?\$)/g;
    protectedText = protectedText.replace(mathRegex, (match) => {
      const idx = mathBlocks.length;
      mathBlocks.push(match);
      return `@@MATH_BLOCK_${idx}@@`;
    });

    // 2. Парсим Markdown
    let html = protectedText;
    if (window.marked) {
      try {
        html = window.marked.parse(protectedText, { gfm: true, breaks: true });
      } catch (e) {
        html = protectedText;
      }
    }

    // 3. Восстанавливаем и рендерим математику через KaTeX напрямую
    html = html.replace(/@@MATH_BLOCK_(\d+)@@/g, (_, idxStr) => {
      const rawMath = mathBlocks[parseInt(idxStr, 10)];
      let latex = rawMath;
      let displayMode = false;

      if (rawMath.startsWith("$$") && rawMath.endsWith("$$")) {
        latex = rawMath.slice(2, -2);
        displayMode = true;
      } else if (rawMath.startsWith("\\[") && rawMath.endsWith("\\]")) {
        latex = rawMath.slice(2, -2);
        displayMode = true;
      } else if (rawMath.startsWith("\\(") && rawMath.endsWith("\\)")) {
        latex = rawMath.slice(2, -2);
        displayMode = false;
      } else if (rawMath.startsWith("$") && rawMath.endsWith("$")) {
        latex = rawMath.slice(1, -1);
        displayMode = false;
      }

      if (window.katex) {
        try {
          return window.katex.renderToString(latex.trim(), {
            displayMode: displayMode,
            throwOnError: false
          });
        } catch (e) {
          return rawMath;
        }
      }
      return rawMath;
    });

    if (isStreaming) {
      html += '<span class="streaming-cursor"></span>';
    }

    element.innerHTML = html;
  }

  // ===========================================================================
  // ИНДИКАЦИЯ ФАЗ И МАРКЕРОВ
  // ===========================================================================
  updatePhaseBadge(phase, customLabel = null) {
    if (!this.genStatusBadge || !this.genStatusText) return;

    this.genStatusBadge.className = `generation-status-badge ${phase}`;
    if (phase === "knowledge_bank") {
      this.genStatusText.innerText = customLabel || "🧠 K2-Horizon (Банк знаний...)";
      this.footerTps.innerText = "[Банк знаний K2]: инжекция латентных представлений в S_l...";
    } else if (phase === "rwkv") {
      this.genStatusText.innerText = customLabel || "⚡ RWKV-7 (Линейное внимание)";
      this.footerTps.innerText = "[RWKV-7]: авторегрессионный вывод токенов...";
    } else if (phase === "done") {
      this.genStatusText.innerText = customLabel || "✓ Ответ готов";
    } else {
      this.genStatusText.innerText = "Готов";
      this.footerTps.innerText = "Готов к генерации";
    }
  }

  // ===========================================================================
  // СИСТЕМНЫЙ СТАТУС И СЕССИИ
  // ===========================================================================
  async fetchStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (data.mode === "mock") {
        this.modeBadge.innerText = "MOCK 0 MB";
        this.modeBadge.style.backgroundColor = "rgba(245, 158, 11, 0.15)";
        this.modeBadge.style.color = "#f59e0b";
      } else {
        this.modeBadge.innerText = "PRODUCTION GPU";
        this.modeBadge.style.backgroundColor = "rgba(16, 185, 129, 0.15)";
        this.modeBadge.style.color = "var(--accent-green)";
      }
      this.updateTelemetryUI(data.telemetry);
    } catch (e) {
      console.warn("Ошибка получения статуса:", e);
    }
  }

  async fetchSessions() {
    try {
      const res = await fetch("/api/sessions");
      this.sessions = await res.json();
      this.sessionsCount.innerText = this.sessions.length;
      this.renderSessionsList();

      if (!this.currentSessionId && this.sessions.length > 0) {
        this.selectSession(this.sessions[0].id);
      }
    } catch (e) {
      console.warn("Ошибка загрузки сессий:", e);
    }
  }

  renderSessionsList() {
    this.sessionsContainer.innerHTML = "";
    this.sessions.forEach((s) => {
      const item = document.createElement("div");
      item.className = `session-item ${s.id === this.currentSessionId ? "active" : ""}`;
      item.onclick = (e) => {
        if (!e.target.closest(".btn-del-session")) {
          this.selectSession(s.id);
        }
      };

      const title = document.createElement("div");
      title.className = "session-name";
      title.innerText = s.title;

      const delBtn = document.createElement("button");
      delBtn.className = "btn-del-session";
      delBtn.innerHTML = '<i class="fa-solid fa-trash"></i>';
      delBtn.title = "Удалить диалог";
      delBtn.onclick = (e) => {
        e.stopPropagation();
        this.deleteSession(s.id);
      };

      item.appendChild(title);
      item.appendChild(delBtn);
      this.sessionsContainer.appendChild(item);
    });
  }

  async selectSession(sessionId) {
    this.currentSessionId = sessionId;
    this.renderSessionsList();

    try {
      const res = await fetch(`/api/sessions/${sessionId}`);
      const session = await res.json();
      this.currentChatTitle.innerText = session.title;
      this.renderMessages(session.messages || []);

      if (session.params) {
        if (session.params.gate_multiplier !== undefined) {
          this.gateSlider.value = session.params.gate_multiplier;
          this.gateVal.innerText = `${session.params.gate_multiplier.toFixed(2)}x`;
          this.footerGate.innerText = `Гейт памяти: x${session.params.gate_multiplier.toFixed(2)}`;
        }
        if (session.params.enable_knowledge_bank !== undefined) {
          this.bankToggle.checked = session.params.enable_knowledge_bank;
        }
        if (session.params.enable_memory_bus !== undefined && this.memoryToggle) {
          this.memoryToggle.checked = session.params.enable_memory_bus;
        }
        if (session.params.enable_reasoning !== undefined && this.reasoningToggle) {
          this.reasoningToggle.checked = session.params.enable_reasoning;
        }
      }
    } catch (e) {
      console.error("Ошибка выбора сессии:", e);
    }
  }

  renderMessages(messages) {
    this.messagesContainer.innerHTML = "";
    if (messages.length === 0) {
      const welcome = document.createElement("div");
      welcome.style.textAlign = "center";
      welcome.style.color = "var(--text-dim)";
      welcome.style.marginTop = "40px";
      welcome.innerHTML = `
        <div style="font-size: 32px; margin-bottom: 12px; color: var(--accent-cyan);"><i class="fa-solid fa-brain"></i></div>
        <h3>RWKV-7 + K2-Horizon Studio</h3>
        <p style="font-size: 13px; max-width: 480px; margin: 8px auto; line-height: 1.5;">
          Задайте математическую задачу или вопрос. Рекуррентная память RWKV-7 синхронизируется с банком знаний K2-Horizon, а формулы KaTeX рендерятся в реальном времени.
        </p>
      `;
      this.messagesContainer.appendChild(welcome);
      return;
    }

    messages.forEach((m) => {
      this.appendMessageBubble(m.role, m.content, false);
    });
    this.scrollToBottom();
  }

  appendMessageBubble(role, content = "", isStreaming = false) {
    const bubble = document.createElement("div");
    bubble.className = `message-bubble ${role}`;

    const author = document.createElement("div");
    author.className = "message-author";
    author.innerText = role === "user" ? "Вы" : "RWKV-7 Hybrid";

    const contentDiv = document.createElement("div");
    contentDiv.className = "message-content";

    if (role === "user") {
      contentDiv.innerText = content;
    } else {
      this.renderFormattedContent(contentDiv, content, isStreaming);
    }

    bubble.appendChild(author);
    bubble.appendChild(contentDiv);
    this.messagesContainer.appendChild(bubble);
    return contentDiv;
  }

  async createNewSession() {
    try {
      const res = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Новый диалог" })
      });
      const s = await res.json();
      await this.fetchSessions();
      this.selectSession(s.id);
    } catch (e) {
      console.error("Ошибка создания сессии:", e);
    }
  }

  async deleteSession(sessionId) {
    if (!confirm("Удалить этот диалог?")) return;
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
      if (this.currentSessionId === sessionId) {
        this.currentSessionId = null;
      }
      await this.fetchSessions();
    } catch (e) {
      console.error("Ошибка удаления сессии:", e);
    }
  }

  async clearCurrentChat() {
    if (!this.currentSessionId || !confirm("Очистить историю сообщений?")) return;
    try {
      await fetch(`/api/sessions/${this.currentSessionId}/clear`, { method: "POST" });
      this.renderMessages([]);
    } catch (e) {
      console.error("Ошибка очистки:", e);
    }
  }

  async updateConfig(payload) {
    try {
      await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
    } catch (e) {
      console.warn("Ошибка обновления конфигурации:", e);
    }
  }

  // ===========================================================================
  // ОТПРАВКА СООБЩЕНИЯ И ПОТОКОВАЯ ПЛАВНАЯ ГЕНЕРАЦИЯ
  // ===========================================================================
  handleStopGeneration() {
    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
    }
    this.isGenerating = false;
  }

  async handleSendMessage() {
    const text = this.userInput.value.trim();
    if (!text || this.isGenerating || !this.currentSessionId) return;

    this.userInput.value = "";
    this.userInput.style.height = "auto";
    this.isGenerating = true;

    // Переключение кнопок отправки / остановки
    this.btnSend.style.display = "none";
    if (this.btnStop) this.btnStop.style.display = "flex";

    // Отображаем сообщение пользователя и создаем пузырь ассистента
    this.appendMessageBubble("user", text);
    const assistantBubble = this.appendMessageBubble("assistant", "", true);
    this.scrollToBottom();

    // Начальный статус
    this.updatePhaseBadge("rwkv", "⚡ RWKV-7 запуск...");

    const requestPayload = {
      session_id: this.currentSessionId,
      message: text,
      params: {
        temperature: parseFloat(this.tempSlider.value),
        top_p: parseFloat(this.toppSlider.value),
        presence_penalty: parseFloat(this.presSlider.value),
        max_tokens: parseInt(this.maxTokensSlider.value),
        gate_multiplier: parseFloat(this.gateSlider.value),
        enable_knowledge_bank: this.bankToggle.checked,
        enable_memory_bus: this.memoryToggle ? this.memoryToggle.checked : true,
        enable_reasoning: this.reasoningToggle ? this.reasoningToggle.checked : false,
        knowledge_bank_device: this.bankDeviceSelect.value
      }
    };

    this.abortController = new AbortController();

    // Буфер и таймер плавной кинематографичной печати
    let fullAssistantText = "";
    let chunkSegments = []; // [{ chunkIndex, text }]
    let tokenQueue = [];
    let isStreamActive = true;
    let lastTelemetry = null;
    let t0 = performance.now();

    const renderChunksOrFull = (isStreaming) => {
      if (chunkSegments.length <= 1) {
        this.renderFormattedContent(assistantBubble, fullAssistantText, isStreaming);
        return;
      }
      assistantBubble.innerHTML = "";
      chunkSegments.forEach((seg, idx) => {
        const span = document.createElement("span");
        span.className = (seg.chunkIndex % 2 === 0) ? "chunk-even" : "chunk-odd";
        span.title = `Чанк #${seg.chunkIndex} (от банка K2)`;
        const isLast = (idx === chunkSegments.length - 1);
        this.renderFormattedContent(span, seg.text, isStreaming && isLast);
        assistantBubble.appendChild(span);
      });
    };

    // Плавная очередь рендеринга (таймер с интервалом 12 мс для шелковистой плавности)
    const smoothTypingTimer = setInterval(() => {
      if (tokenQueue.length > 0) {
        // Берем порцию: если накопилось много, берем чуть больше, чтобы не отставать
        const takeCount = tokenQueue.length > 8 ? 2 : 1;
        for (let i = 0; i < takeCount && tokenQueue.length > 0; i++) {
          const item = tokenQueue.shift();
          fullAssistantText += item.token;
          if (chunkSegments.length === 0 || chunkSegments[chunkSegments.length - 1].chunkIndex !== item.chunkIndex) {
            chunkSegments.push({ chunkIndex: item.chunkIndex, text: item.token });
          } else {
            chunkSegments[chunkSegments.length - 1].text += item.token;
          }
        }
        renderChunksOrFull(true);
        this.scrollToBottom();
      } else if (!isStreamActive) {
        clearInterval(smoothTypingTimer);
        // Финальный рендеринг без курсора
        renderChunksOrFull(false);

        // Добавляем маркер завершения ответа
        const totalDurationSec = Math.max(0.1, (performance.now() - t0) / 1000);
        const tokCount = lastTelemetry ? (lastTelemetry.current_step || 1) : Math.round(fullAssistantText.length / 3.5);
        const tps = lastTelemetry && lastTelemetry.tokens_per_second ? lastTelemetry.tokens_per_second : (tokCount / totalDurationSec);

        const markerDiv = document.createElement("div");
        markerDiv.className = "message-completion-marker";
        markerDiv.innerHTML = `
          <i class="fa-solid fa-circle-check"></i>
          <span>Ответ сформирован • ${tokCount} токенов • ${tps.toFixed(1)} tok/s • Гейт x${parseFloat(this.gateSlider.value).toFixed(2)}</span>
        `;
        assistantBubble.appendChild(markerDiv);
        this.scrollToBottom();

        this.updatePhaseBadge("done", "✓ Ответ сформирован");
        this.finishStreamUI();
      }
    }, 12);

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestPayload),
        signal: this.abortController.signal
      });

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        const chunkStr = decoder.decode(value);
        const lines = chunkStr.split("\n");

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const dataStr = line.replace("data: ", "").trim();
            if (dataStr === "[DONE]") {
              break;
            }

            try {
              const data = JSON.parse(dataStr);
              if (data.token) {
                const cIdx = (data.telemetry && data.telemetry.chunk_index !== undefined) ? data.telemetry.chunk_index : 0;
                tokenQueue.push({ token: data.token, chunkIndex: cIdx });
              }
              if (data.phase) {
                this.updatePhaseBadge(data.phase);
              }
              if (data.telemetry) {
                lastTelemetry = data.telemetry;
                this.updateTelemetryUI(data.telemetry);
              }
            } catch (err) {
              // частичный чанк
            }
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        tokenQueue.push({ token: `\n\n[Ошибка связи с сервером: ${err}]`, chunkIndex: 0 });
      } else {
        tokenQueue.push({ token: " *(генерация остановлена пользователем)*", chunkIndex: 0 });
      }
    } finally {
      isStreamActive = false;
      this.abortController = null;
      await this.fetchSessions();
    }
  }

  finishStreamUI() {
    this.isGenerating = false;
    this.btnSend.style.display = "flex";
    if (this.btnStop) this.btnStop.style.display = "none";
  }

  updateTelemetryUI(tel) {
    if (!tel) return;
    if (tel.vram_used_gb !== undefined) this.vramVal.innerText = `${tel.vram_used_gb.toFixed(2)} GB`;
    if (tel.ram_used_mb !== undefined) this.ramVal.innerText = `${tel.ram_used_mb.toFixed(0)} MB`;
    if (tel.tokens_per_second !== undefined) this.footerTps.innerText = `${tel.tokens_per_second.toFixed(1)} tok/s`;

    if (tel.layer_gates && tel.layer_gates.length === 24) {
      tel.layer_gates.forEach((g, idx) => {
        const bar = document.getElementById(`gate-col-${idx}`);
        if (bar) {
          const h = Math.min(48, Math.max(3, Math.round(g * 600)));
          bar.style.height = `${h}px`;
          bar.title = `Слой ${idx}: ${g.toFixed(4)}`;
        }
      });
    }
  }

  startTelemetryLoop() {
    setInterval(async () => {
      if (!this.isGenerating) {
        try {
          const res = await fetch("/api/telemetry");
          const tel = await res.json();
          this.updateTelemetryUI(tel);
        } catch (e) {}
      }
    }, 4000);
  }

  scrollToBottom() {
    this.messagesContainer.scrollTop = this.messagesContainer.scrollHeight;
  }
}

// Запуск приложения при загрузке страницы
document.addEventListener("DOMContentLoaded", () => {
  window.app = new RWKVStudioApp();
});
