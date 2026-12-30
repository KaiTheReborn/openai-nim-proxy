// server.js - OpenAI to NVIDIA NIM API Proxy
const express = require('express');
const cors = require('cors');
const axios = require('axios');
const { StringDecoder } = require('string_decoder');

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json({ limit: '100mb' }));
app.use(express.urlencoded({ limit: '100mb', extended: true }));

// NVIDIA NIM API configuration
const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;

// 🔥 REASONING DISPLAY TOGGLE - Shows/hides reasoning in output
const SHOW_REASONING = false; // Set to true to show reasoning with <think> tags

// 🔥 THINKING MODE TOGGLE - Enables thinking for specific models that support it
const ENABLE_THINKING_MODE = false; // Set to true to enable chat_template_kwargs thinking parameter

// Model mapping (adjust based on available NIM models)
const MODEL_MAPPING = {
  'mimi': 'minimaxai/minimax-m3.1-flash',
  'memestic': 'mistralai/mistral-large-4-1t-a52b',
  'dsv4': 'deepseek-ai/deepseek-v4.1-flash',
  'glms5': 'z-ai/glm-5.3-flash',
  'qwen': 'qwen/Qwen4-35B-A3B',
  'kim': 'moonshotai/kimi-k3.1-pro',
  'gemini-pro': 'qwen/qwen3-next-80b-a3b-thinking'
};

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'OpenAI to NVIDIA NIM Proxy',
    reasoning_display: SHOW_REASONING,
    thinking_mode: ENABLE_THINKING_MODE
  });
});

// List models endpoint (OpenAI compatible)
app.get('/v1/models', (req, res) => {
  const models = Object.keys(MODEL_MAPPING).map(model => ({
    id: model,
    object: 'model',
    created: Date.now(),
    owned_by: 'nvidia-nim-proxy'
  }));

  res.json({
    object: 'list',
    data: models
  });
});

// Chat completions endpoint (main proxy)
app.post('/v1/chat/completions', async (req, res) => {
  const isStream = Boolean(req.body?.stream);
  let keepAlive;
  let upstreamStream;

  res.on('close', () => {
    clearInterval(keepAlive);
    if (upstreamStream && !res.writableEnded && !upstreamStream.destroyed) {
      upstreamStream.destroy();
    }
  });

  try {
    const { model, messages, temperature, max_tokens } = req.body || {};

    // Send keep-alive bytes every 15s to prevent idle 504 timeouts
    keepAlive = setInterval(() => {
      if (res.writableEnded || res.destroyed) {
        clearInterval(keepAlive);
        return;
      }
      if (!res.headersSent) {
        res.setHeader('X-Accel-Buffering', 'no');
        if (isStream) {
          res.setHeader('Content-Type', 'text/event-stream');
          res.setHeader('Cache-Control', 'no-cache');
          res.setHeader('Connection', 'keep-alive');
        } else {
          res.setHeader('Content-Type', 'application/json');
        }
      }
      res.write(isStream ? ': keep-alive\n\n' : ' ');
    }, 15000);

    // Smart model selection with fallback
    let nimModel = MODEL_MAPPING[model];
    if (!nimModel) {
      if (model) {
        try {
          await axios.post(`${NIM_API_BASE}/chat/completions`, {
            model: model,
            messages: [{ role: 'user', content: 'test' }],
            max_tokens: 1
          }, {
            headers: {
              'Authorization': `Bearer ${NIM_API_KEY}`,
              'Content-Type': 'application/json'
            },
            validateStatus: (status) => status < 500,
            timeout: 0
          }).then(probeRes => {
            if (probeRes.status >= 200 && probeRes.status < 300) {
              nimModel = model;
            }
          });
        } catch (e) {}
      }

      if (!nimModel) {
        const modelLower = (model || '').toLowerCase();
        if (modelLower.includes('gpt-4') || modelLower.includes('claude-opus') || modelLower.includes('405b')) {
          nimModel = 'meta/llama-3.1-405b-instruct';
        } else if (modelLower.includes('claude') || modelLower.includes('gemini') || modelLower.includes('70b')) {
          nimModel = 'meta/llama-3.1-70b-instruct';
        } else {
          nimModel = 'meta/llama-3.1-8b-instruct';
        }
      }
    }

    console.log(`[${new Date().toISOString()}] -> ${nimModel} (stream=${isStream})`);

    // Transform OpenAI request to NIM format
    const nimRequest = {
      model: nimModel,
      messages: messages,
      temperature: temperature ?? 0.6,
      max_tokens: max_tokens ?? 9024,
      extra_body: ENABLE_THINKING_MODE ? { chat_template_kwargs: { thinking: true } } : undefined,
      stream: isStream
    };

    // Make request to NVIDIA NIM API
    const response = await axios.post(`${NIM_API_BASE}/chat/completions`, nimRequest, {
      headers: {
        'Authorization': `Bearer ${NIM_API_KEY}`,
        'Content-Type': 'application/json'
      },
      responseType: isStream ? 'stream' : 'json',
      timeout: 0
    });

    if (isStream) {
      upstreamStream = response.data;
      if (res.writableEnded || res.destroyed) {
        clearInterval(keepAlive);
        upstreamStream.destroy();
        return;
      }

      if (!res.headersSent) {
        res.setHeader('X-Accel-Buffering', 'no');
        res.setHeader('Content-Type', 'text/event-stream');
        res.setHeader('Cache-Control', 'no-cache');
        res.setHeader('Connection', 'keep-alive');
      }

      const decoder = new StringDecoder('utf8');
      let buffer = '';
      let reasoningStarted = false;

      const processLine = (rawLine) => {
        if (res.writableEnded || res.destroyed) return;
        const line = rawLine.trim();
        if (!line.startsWith('data:')) return;

        const payload = line.slice(5).trim();
        if (!payload) return;

        if (payload === '[DONE]') {
          res.write('data: [DONE]\n\n');
          return;
        }

        let data;
        try {
          data = JSON.parse(payload);
        } catch (e) {
          console.error('Skipping invalid SSE JSON:', e.message, payload.slice(0, 200));
          return;
        }

        const delta = data.choices?.[0]?.delta;
        if (delta) {
          const reasoning = delta.reasoning_content;
          const content = delta.content;

          if (SHOW_REASONING) {
            let combinedContent = '';

            if (reasoning && !reasoningStarted) {
              combinedContent = '<think>\n' + reasoning;
              reasoningStarted = true;
            } else if (reasoning) {
              combinedContent = reasoning;
            }

            if (content && reasoningStarted) {
              combinedContent += '</think>\n\n' + content;
              reasoningStarted = false;
            } else if (content) {
              combinedContent += content;
            }

            if (combinedContent) {
              delta.content = combinedContent;
            }
            delete delta.reasoning_content;
          } else {
            delta.content = content || '';
            delete delta.reasoning_content;
          }
        }

        res.write(`data: ${JSON.stringify(data)}\n\n`);
      };

      upstreamStream.on('data', (chunk) => {
        buffer += decoder.write(chunk);
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        lines.forEach(processLine);
      });

      upstreamStream.on('end', () => {
        clearInterval(keepAlive);
        buffer += decoder.end();
        if (buffer.trim()) {
          processLine(buffer);
          buffer = '';
        }
        if (!res.writableEnded && !res.destroyed) {
          res.end();
        }
      });

      upstreamStream.on('error', (err) => {
        clearInterval(keepAlive);
        console.error('Stream error:', err.message);
        if (!res.writableEnded && !res.destroyed) {
          res.end(`data: ${JSON.stringify({
            error: {
              message: err.message || 'Stream error',
              type: 'stream_error',
              code: 502
            }
          })}\n\n`);
        }
      });
    } else {
      clearInterval(keepAlive);
      if (res.writableEnded || res.destroyed) return;

      if (!Array.isArray(response.data?.choices) || response.data.choices.length === 0) {
        const err = new Error(`Upstream returned no choices: ${JSON.stringify(response.data).slice(0, 300)}`);
        err.response = { status: 502, data: response.data };
        throw err;
      }

      // Transform NIM response to OpenAI format with reasoning
      const openaiResponse = {
        id: `chatcmpl-${Date.now()}`,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model: model,
        choices: response.data.choices.map(choice => {
          let fullContent = choice.message?.content || '';

          if (SHOW_REASONING && choice.message?.reasoning_content) {
            fullContent = '<think>\n' + choice.message.reasoning_content + '\n</think>\n\n' + fullContent;
          }

          return {
            index: choice.index,
            message: {
              role: choice.message?.role || 'assistant',
              content: fullContent
            },
            finish_reason: choice.finish_reason
          };
        }),
        usage: response.data.usage || {
          prompt_tokens: 0,
          completion_tokens: 0,
          total_tokens: 0
        }
      };

      if (res.headersSent) {
        res.end(JSON.stringify(openaiResponse));
      } else {
        res.json(openaiResponse);
      }
    }
  } catch (error) {
    clearInterval(keepAlive);
    if (upstreamStream && !upstreamStream.destroyed) {
      upstreamStream.destroy();
    }

    const status = error.response?.status || 500;
    const isStreamErr = typeof error.response?.data?.pipe === 'function';
    const data = !isStreamErr ? error.response?.data : undefined;
    const rawMessage =
      data?.error?.message ||
      (typeof data?.error === 'string' ? data.error : '') ||
      data?.detail ||
      data?.title ||
      (typeof data === 'string' ? data : '') ||
      error.message ||
      'Internal server error';
    const message = (
      typeof rawMessage === 'string' ? rawMessage : JSON.stringify(rawMessage)
    ).slice(0, 500);

    console.error('Proxy error:', status, message, data || '');

    const errBody = {
      error: {
        message,
        type: 'invalid_request_error',
        code: status
      }
    };

    if (res.headersSent) {
      if (!res.writableEnded && !res.destroyed) {
        if (isStream) {
          res.end(`data: ${JSON.stringify(errBody)}\n\n`);
        } else {
          res.end(JSON.stringify({
            id: `chatcmpl-err-${Date.now()}`,
            object: 'chat.completion',
            created: Math.floor(Date.now() / 1000),
            model: req.body?.model || 'proxy-error',
            choices: [{
              index: 0,
              message: {
                role: 'assistant',
                content: `[PROXY ERROR ${status}]: ${message}`
              },
              finish_reason: 'stop'
            }],
            usage: {
              prompt_tokens: 0,
              completion_tokens: 0,
              total_tokens: 0
            }
          }));
        }
      }
      return;
    }

    if (!res.writableEnded && !res.destroyed) {
      res.status(status).json(errBody);
    }
  }
});

// Catch-all for unsupported endpoints
app.all('*', (req, res) => {
  res.status(404).json({
    error: {
      message: `Endpoint ${req.path} not found`,
      type: 'invalid_request_error',
      code: 404
    }
  });
});

const server = app.listen(PORT, () => {
  console.log(`OpenAI to NVIDIA NIM Proxy running on port ${PORT}`);
  console.log(`Health check: http://localhost:${PORT}/health`);
  console.log(`Reasoning display: ${SHOW_REASONING ? 'ENABLED' : 'DISABLED'}`);
  console.log(`Thinking mode: ${ENABLE_THINKING_MODE ? 'ENABLED' : 'DISABLED'}`);
  if (!NIM_API_KEY) {
    console.warn('WARNING: NIM_API_KEY environment variable is not set!');
  }
});
server.timeout = 0;
server.requestTimeout = 0;
