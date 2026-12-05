import 'dotenv/config';
import crypto from 'crypto';
import express from 'express';
import http from 'http';
import path from 'path';
import {fileURLToPath} from 'url';
import {GoogleGenAI, Modality} from '@google/genai';
import type {Content, LiveServerMessage} from '@google/genai';
import {WebSocket, WebSocketServer} from 'ws';
import {buildProjectBackupZip} from './server/zipBuilder.ts';
import {
  JARVIS_FUNCTION_DECLARATIONS,
  SUPPORTED_APPS,
  buildJarvisSystemInstruction,
  formatCurrentDateTimeForTimezone,
  resolveAppOrWebsite,
  validateSafeExternalUrl,
} from './server/jarvisConfig.ts';
import type {
  GroundingSource,
  PendingAction,
  ReminderItem,
  VoicePersona,
} from './shared/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

function getGenAIClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Please add it in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function cleanTextForSpeech(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '$1')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/[*_~#>]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 500);
}

function extractGroundingSources(
  groundingChunks?: Array<{web?: {uri?: string; title?: string}}>
): GroundingSource[] {
  if (!Array.isArray(groundingChunks)) return [];
  const seen = new Set<string>();
  const sources: GroundingSource[] = [];
  for (const chunk of groundingChunks) {
    const uri = chunk.web?.uri;
    if (!uri) continue;
    const safeUri = validateSafeExternalUrl(uri);
    if (!safeUri || seen.has(safeUri)) continue;
    seen.add(safeUri);
    sources.push({
      title: (chunk.web?.title || safeUri).slice(0, 120),
      uri: safeUri,
    });
  }
  return sources;
}

function formatErrorMessage(err: unknown): {status: number; message: string} {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('GEMINI_API_KEY')) {
    return {
      status: 503,
      message:
        'সোনা, সার্ভারে Gemini API key এখনো সেট করা হয়নি। অনুগ্রহ করে Settings > Secrets প্যানেলে API key চেক করো।',
    };
  }
  if (raw.includes('PERMISSION_DENIED') || raw.includes('API_KEY_INVALID') || raw.includes('403')) {
    return {
      status: 403,
      message:
        'সোনা, API key-টি অনুমোদিত নয়। অনুগ্রহ করে Settings > Secrets প্যানেলে তোমার Gemini API key যাচাই করো।',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return {
      status: 429,
      message:
        'সোনা, এখন অনেক বেশি অনুরোধ এসেছে বা কোটা শেষ হয়ে গেছে। একটু পর আবার চেষ্টা করো প্লিজ।',
    };
  }
  return {
    status: 500,
    message: `সোনা, দুঃখিত—সার্ভারে একটি সমস্যা হয়েছে: ${raw.slice(0, 180)}`,
  };
}

function sanitizeVoiceName(voice?: unknown): VoicePersona {
  return voice === 'Zephyr' ? 'Zephyr' : 'Kore';
}

function buildPendingActionFromToolCall(
  name: string,
  args: Record<string, unknown>,
  reminders: ReminderItem[],
  source: 'chat' | 'live',
  callId?: string
): {
  action?: PendingAction;
  toolResult: Record<string, unknown>;
} {
  if (name === 'open_app_or_website') {
    const target = typeof args.target === 'string' ? args.target : '';
    const searchQuery = typeof args.searchQuery === 'string' ? args.searchQuery : undefined;
    const resolved = resolveAppOrWebsite(target, searchQuery);
    if (!resolved.valid || !resolved.url) {
      return {
        toolResult: {
          status: 'rejected',
          error: resolved.error || 'অবৈধ বা অসমর্থিত অ্যাপ/ওয়েবসাইট।',
        },
      };
    }

    const action: PendingAction = {
      id: crypto.randomUUID(),
      callId,
      source,
      type: 'open_app_or_website',
      label: `${resolved.appName} খুলুন`,
      description: searchQuery
        ? `${resolved.appName}-এ "${searchQuery}" খুঁজতে খুলতে চাও?`
        : `${resolved.appName} (${resolved.url}) খুলতে অনুমতি দাও।`,
      status: 'pending',
      payload: {
        appName: resolved.appName,
        url: resolved.url,
        androidIntentUrl: resolved.androidIntentUrl,
        isExternalApp: resolved.isExternalApp,
      },
    };
    return {
      action,
      toolResult: {
        status: 'awaiting_user_permission',
        target: resolved.appName,
        url: resolved.url,
        instruction:
          'Do NOT claim the app is already open. Politely ask সোনা to tap the permission button to open it.',
      },
    };
  }

  if (name === 'create_reminder') {
    const title = typeof args.title === 'string' ? args.title.trim().slice(0, 120) : '';
    const datetimeIso = typeof args.datetimeIso === 'string' ? args.datetimeIso.trim() : '';
    const humanTime = typeof args.humanTime === 'string' ? args.humanTime.trim().slice(0, 80) : '';
    const note = typeof args.note === 'string' ? args.note.trim().slice(0, 200) : undefined;

    if (!title || !datetimeIso || Number.isNaN(Date.parse(datetimeIso))) {
      return {
        toolResult: {
          status: 'invalid_parameters',
          error: 'সঠিক শিরোনাম ও সময় (ISO datetime) প্রয়োজন।',
        },
      };
    }

    const action: PendingAction = {
      id: crypto.randomUUID(),
      callId,
      source,
      type: 'create_reminder',
      label: `রিমাইন্ডার সেট: ${title}`,
      description: `${humanTime || new Date(datetimeIso).toLocaleString('bn-BD')} — এই রিমাইন্ডারটি সেভ ও নোটিফিকেশন চালু করবো?`,
      status: 'pending',
      payload: {
        title,
        datetimeIso,
        humanTime: humanTime || new Date(datetimeIso).toLocaleString('bn-BD'),
        note,
      },
    };
    return {
      action,
      toolResult: {
        status: 'awaiting_user_permission',
        title,
        datetimeIso,
        instruction:
          'Do NOT say the reminder is already saved. Ask সোনা sweetly to confirm saving this reminder.',
      },
    };
  }

  if (name === 'delete_reminder') {
    const reminderId = typeof args.reminderId === 'string' ? args.reminderId.trim() : undefined;
    const title = typeof args.title === 'string' ? args.title.trim().slice(0, 120) : '';
    const match = reminders.find(
      (r) =>
        (reminderId && r.id === reminderId) ||
        (title && r.title.toLowerCase().includes(title.toLowerCase()))
    );

    if (!match) {
      return {
        toolResult: {
          status: 'not_found',
          error: `"${title || reminderId || ''}" নামে কোনো রিমাইন্ডার পাওয়া যায়নি।`,
        },
      };
    }

    const action: PendingAction = {
      id: crypto.randomUUID(),
      callId,
      source,
      type: 'delete_reminder',
      label: `রিমাইন্ডার মুছুন: ${match.title}`,
      description: `"${match.title}" রিমাইন্ডারটি মুছে ফেলতে নিশ্চিত করো।`,
      status: 'pending',
      payload: {
        reminderId: match.id,
        title: match.title,
      },
    };
    return {
      action,
      toolResult: {
        status: 'awaiting_user_permission',
        title: match.title,
        instruction:
          'Do NOT say the reminder is deleted yet. Ask সোনা to confirm deleting this reminder.',
      },
    };
  }

  return {
    toolResult: {status: 'unsupported_tool', error: `Unknown tool: ${name}`},
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({limit: '12mb'}));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      hasApiKey: Boolean(process.env.GEMINI_API_KEY),
      supportedAppsCount: SUPPORTED_APPS.length,
    });
  });

  app.get('/api/apps', (_req, res) => {
    res.json({apps: SUPPORTED_APPS});
  });

  // Complete Project ZIP Backup (Web PWA + Backend + Native Android Kotlin/Compose + GitHub Actions APK workflow)
  // Strictly excludes secrets (.env), symlinks, node_modules, dist, and build caches.
  app.get('/api/export-zip', (_req, res) => {
    try {
      const zipBuffer = buildProjectBackupZip(__dirname);
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="maya-ai-pwa-android-backup.zip"'
      );
      res.setHeader('Content-Length', String(zipBuffer.length));
      res.setHeader('Cache-Control', 'no-store');
      res.send(zipBuffer);
    } catch (err) {
      console.error('[/api/export-zip] error:', err);
      res.status(500).json({error: 'প্রজেক্ট ZIP তৈরি করতে সমস্যা হয়েছে।'});
    }
  });

  app.post('/api/chat', async (req, res) => {
    try {
      const {message, history, timezone, reminders} = req.body as {
        message?: unknown;
        history?: unknown;
        timezone?: unknown;
        reminders?: unknown;
      };

      if (typeof message !== 'string' || !message.trim()) {
        res.status(400).json({error: 'সোনা, দয়া করে কিছু লেখো বা বলো!'});
        return;
      }

      const trimmedMessage = message.trim().slice(0, 4000);
      const tz = typeof timezone === 'string' ? timezone.slice(0, 64) : 'Asia/Dhaka';
      const safeReminders: ReminderItem[] = Array.isArray(reminders)
        ? reminders
            .filter(
              (r): r is ReminderItem =>
                Boolean(r && typeof r === 'object' && typeof r.id === 'string' && typeof r.title === 'string')
            )
            .slice(0, 50)
        : [];

      const rawHistory: Array<{role: 'user' | 'model'; text: string}> = [];
      if (Array.isArray(history)) {
        for (const item of history.slice(-24)) {
          if (
            item &&
            typeof item === 'object' &&
            (item.role === 'user' || item.role === 'assistant') &&
            typeof item.text === 'string' &&
            item.text.trim() &&
            !item.isError &&
            !item.isGreeting
          ) {
            const role: 'user' | 'model' =
              item.role === 'assistant' ? 'model' : 'user';
            const text = item.text.trim().slice(0, 2000);
            const prev = rawHistory[rawHistory.length - 1];
            if (prev && prev.role === role) {
              prev.text = `${prev.text}\n${text}`.slice(0, 3000);
            } else {
              rawHistory.push({role, text});
            }
          }
        }
      }

      // Gemini multi-turn history must begin with a user turn and end on model
      // before appending the new user turn.
      while (rawHistory.length > 0 && rawHistory[0].role !== 'user') {
        rawHistory.shift();
      }
      if (rawHistory.length > 0 && rawHistory[rawHistory.length - 1].role === 'user') {
        rawHistory.pop();
      }

      const safeHistory: Content[] = rawHistory.slice(-18).map((entry) => ({
        role: entry.role,
        parts: [{text: entry.text}],
      }));

      const hasOngoingConversation = safeHistory.length > 0;
      const contents: Content[] = [
        ...safeHistory,
        {role: 'user', parts: [{text: trimmedMessage}]},
      ];

      const ai = getGenAIClient();

      const hybridTools = [
        {googleSearch: {}},
        {functionDeclarations: JARVIS_FUNCTION_DECLARATIONS},
      ];
      const functionOnlyTools = [
        {functionDeclarations: JARVIS_FUNCTION_DECLARATIONS},
      ];
      const hybridToolConfig = {includeServerSideToolInvocations: true};

      const callModelWithFallback = async (turnContents: Content[]) => {
        const attempts: Array<{
          model: string;
          tools: typeof hybridTools | typeof functionOnlyTools;
          toolConfig?: typeof hybridToolConfig;
          searchEnabled: boolean;
        }> = [
          {
            model: 'gemini-4-hydrogen',
            tools: hybridTools,
            toolConfig: hybridToolConfig,
            searchEnabled: true,
          },
          {
            model: 'gemini-3.1-flash-lite',
            tools: hybridTools,
            toolConfig: hybridToolConfig,
            searchEnabled: true,
          },
          {
            model: 'gemini-4-hydrogen',
            tools: functionOnlyTools,
            searchEnabled: false,
          },
          {
            model: 'gemini-3.1-flash-lite',
            tools: functionOnlyTools,
            searchEnabled: false,
          },
        ];

        let lastErr: unknown;
        for (const attempt of attempts) {
          try {
            const systemInstruction = buildJarvisSystemInstruction({
              timezone: tz,
              isLiveVoice: false,
              hasOngoingConversation,
              searchAvailable: attempt.searchEnabled,
            });
            const response = await ai.models.generateContent({
              model: attempt.model,
              contents: turnContents,
              config: {
                systemInstruction,
                tools: attempt.tools,
                ...(attempt.toolConfig ? {toolConfig: attempt.toolConfig} : {}),
              },
            });
            return {
              modelUsed: attempt.model,
              searchEnabled: attempt.searchEnabled,
              response,
            };
          } catch (err) {
            lastErr = err;
            const msg = err instanceof Error ? err.message : String(err);
            const isRetryableErr =
              msg.includes('429') ||
              msg.includes('RESOURCE_EXHAUSTED') ||
              msg.includes('503') ||
              msg.includes('UNAVAILABLE') ||
              msg.includes('400') ||
              msg.includes('INVALID_ARGUMENT');
            console.warn(
              `[/api/chat] attempt ${attempt.model} (search=${attempt.searchEnabled}) failed:`,
              msg.slice(0, 200)
            );
            if (!isRetryableErr) {
              throw err;
            }
          }
        }
        throw lastErr;
      };

      const firstTurn = await callModelWithFallback(contents);
      const response1 = firstTurn.response;

      const pendingActions: PendingAction[] = [];
      let finalResponse = response1;
      const groundingSourcesMap = new Map<string, GroundingSource>();

      for (const src of extractGroundingSources(
        response1.candidates?.[0]?.groundingMetadata?.groundingChunks
      )) {
        groundingSourcesMap.set(src.uri, src);
      }

      const functionCalls = response1.functionCalls;
      const previousContent = response1.candidates?.[0]?.content;

      if (functionCalls && functionCalls.length > 0 && previousContent) {
        const functionResponseParts = functionCalls.map((call) => {
          const callName = call.name || '';
          const args = (call.args || {}) as Record<string, unknown>;

          if (callName === 'get_current_datetime') {
            return {
              functionResponse: {
                id: call.id,
                name: callName,
                response: formatCurrentDateTimeForTimezone(tz),
              },
            };
          }

          if (callName === 'list_reminders') {
            const includeCompleted = Boolean(args.includeCompleted);
            const filtered = includeCompleted
              ? safeReminders
              : safeReminders.filter((r) => !r.completed);
            return {
              functionResponse: {
                id: call.id,
                name: callName,
                response: {
                  count: filtered.length,
                  reminders: filtered.map((r) => ({
                    id: r.id,
                    title: r.title,
                    datetimeIso: r.datetimeIso,
                    completed: r.completed,
                    note: r.note || '',
                  })),
                },
              },
            };
          }

          const {action, toolResult} = buildPendingActionFromToolCall(
            callName,
            args,
            safeReminders,
            'chat',
            call.id
          );
          if (action) {
            pendingActions.push(action);
          }

          return {
            functionResponse: {
              id: call.id,
              name: callName,
              response: toolResult,
            },
          };
        });

        const secondTurn = await callModelWithFallback([
          ...contents,
          previousContent,
          {role: 'user', parts: functionResponseParts},
        ]);
        finalResponse = secondTurn.response;

        for (const src of extractGroundingSources(
          finalResponse.candidates?.[0]?.groundingMetadata?.groundingChunks
        )) {
          groundingSourcesMap.set(src.uri, src);
        }
      }

      const replyText =
        finalResponse.text?.trim() ||
        'সোনা, আমি তোমার কথা শুনেছি, কিন্তু উত্তর তৈরি করতে একটু সমস্যা হয়েছে। আবার বলবে প্লিজ?';

      res.json({
        reply: replyText,
        sources: Array.from(groundingSourcesMap.values()),
        pendingActions,
      });
    } catch (err) {
      const {status, message} = formatErrorMessage(err);
      console.error('[/api/chat] error:', err);
      res.status(status).json({error: message});
    }
  });

  app.post('/api/tts', async (req, res) => {
    try {
      const {text, voice} = req.body as {text?: unknown; voice?: unknown};
      if (typeof text !== 'string' || !text.trim()) {
        res.status(400).json({error: 'Text is required for speech synthesis.'});
        return;
      }

      const cleaned = cleanTextForSpeech(text);
      if (!cleaned) {
        res.status(400).json({error: 'No speakable text provided.'});
        return;
      }

      const voiceName = sanitizeVoiceName(voice);
      const ai = getGenAIClient();

      const ttsModels = ['gemini-3.8-flash-lite-tts', 'gemini-3.8-flash-tts'];
      let response: Awaited<ReturnType<typeof ai.models.generateContent>> | null = null;
      let lastTtsErr: unknown = null;

      for (let attempt = 0; attempt < ttsModels.length; attempt++) {
        const ttsModel = ttsModels[attempt];
        try {
          response = await ai.models.generateContent({
            model: ttsModel,
            contents: [
              {
                role: 'user',
                parts: [
                  {
                    text: cleaned,
                    speechMetadata: {
                      style:
                        'Natural, sweet, youthful 22-year-old Bengali woman speaking gentle, warm, affectionate feminine Bengali with clear pronunciation and light feminine pitch',
                    },
                  },
                ],
              },
            ],
            config: {
              responseModalities: ['AUDIO'],
              speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: {voiceName},
                },
              },
            },
          });
          break;
        } catch (err) {
          lastTtsErr = err;
          const msg = err instanceof Error ? err.message : String(err);
          const isTransient =
            msg.includes('429') ||
            msg.includes('RESOURCE_EXHAUSTED') ||
            msg.includes('503') ||
            msg.includes('UNAVAILABLE');
          console.warn(`[/api/tts] ${ttsModel} attempt failed:`, msg.slice(0, 180));
          if (!isTransient || attempt === ttsModels.length - 1) {
            throw err;
          }
          await new Promise((r) => setTimeout(r, 700));
        }
      }

      if (!response) {
        throw lastTtsErr || new Error('TTS failed');
      }

      const base64Audio =
        response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

      if (!base64Audio) {
        res.status(502).json({
          error: 'সোনা, ভয়েস অডিও তৈরি করা যায়নি। একটু পর আবার চেষ্টা করো।',
        });
        return;
      }

      if (req.query.format === 'binary' || req.headers.accept?.includes('audio/wav')) {
        const wavBuffer = Buffer.from(base64Audio, 'base64');
        res.setHeader('Content-Type', 'audio/wav');
        res.setHeader('Content-Length', String(wavBuffer.length));
        res.setHeader('Cache-Control', 'no-store');
        res.send(wavBuffer);
        return;
      }

      res.json({
        audioBase64: base64Audio,
        mimeType: 'audio/wav',
      });
    } catch (err) {
      const {status, message} = formatErrorMessage(err);
      console.error('[/api/tts] error:', err);
      res.status(status).json({error: message});
    }
  });

  app.post('/api/transcribe', async (req, res) => {
    try {
      const {audioBase64, mimeType} = req.body as {
        audioBase64?: unknown;
        mimeType?: unknown;
      };

      if (typeof audioBase64 !== 'string' || audioBase64.length < 32) {
        res.status(400).json({error: 'অডিও ডেটা পাওয়া যায়নি।'});
        return;
      }

      const allowedMimes = new Set([
        'audio/webm',
        'audio/ogg',
        'audio/mp4',
        'audio/wav',
        'audio/mpeg',
        'audio/mp3',
      ]);
      const baseMime =
        typeof mimeType === 'string' ? mimeType.split(';')[0].trim().toLowerCase() : 'audio/webm';
      const safeMime = allowedMimes.has(baseMime) ? baseMime : 'audio/webm';

      const ai = getGenAIClient();
      const response = await ai.models.generateContent({
        model: 'gemini-3.5-transcribe',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: safeMime,
                data: audioBase64,
              },
            },
            {
              text: 'Transcribe this spoken Bengali audio accurately into natural Bengali script (keep English app or brand names naturally if spoken). Output ONLY the transcribed words with no commentary.',
            },
          ],
        },
      });

      const transcript = response.text?.trim() || '';
      res.json({transcript});
    } catch (err) {
      const {status, message} = formatErrorMessage(err);
      console.error('[/api/transcribe] error:', err);
      res.status(status).json({error: message});
    }
  });

  // HTTP server shared by Express & WebSocket
  const server = http.createServer(app);

  // Real-time Gemini Live API bridge on /api/live (isolated with noServer so Vite HMR upgrades on the shared HTTP server still work)
  const wss = new WebSocketServer({noServer: true});

  server.on('upgrade', (req, socket, head) => {
    const reqUrl = new URL(
      req.url || '/',
      `http://${req.headers.host || 'localhost'}`
    );
    if (reqUrl.pathname === '/api/live') {
      wss.handleUpgrade(req, socket, head, (ws) => {
        wss.emit('connection', ws, req);
      });
    }
  });

  wss.on('connection', async (clientWs: WebSocket, req) => {
    const reqUrl = new URL(req.url || '/api/live', `http://${req.headers.host || 'localhost'}`);
    const voiceName = sanitizeVoiceName(reqUrl.searchParams.get('voice'));
    const timezone = reqUrl.searchParams.get('tz') || 'Asia/Dhaka';

    let sessionReminders: ReminderItem[] = [];
    let closed = false;
    let liveSession: Awaited<ReturnType<GoogleGenAI['live']['connect']>> | null = null;

    const sendSafe = (payload: Record<string, unknown>) => {
      if (!closed && clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(JSON.stringify(payload));
      }
    };

    try {
      const ai = getGenAIClient();
      const connectLive = async (includeSearch: boolean) => {
        const systemInstruction = buildJarvisSystemInstruction({
          timezone,
          isLiveVoice: true,
          searchAvailable: includeSearch,
        });
        const tools = includeSearch
          ? [{googleSearch: {}}, {functionDeclarations: JARVIS_FUNCTION_DECLARATIONS}]
          : [{functionDeclarations: JARVIS_FUNCTION_DECLARATIONS}];

        return ai.live.connect({
          model: 'gemini-3.8-live',
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: {voiceName},
              },
            },
            systemInstruction,
            inputAudioTranscription: {},
            outputAudioTranscription: {},
            tools,
          },
          callbacks: {
            onopen: () => {
              sendSafe({type: 'ready', voice: voiceName});
            },
            onmessage: (message: LiveServerMessage) => {
              const serverContent = message.serverContent;
              if (serverContent?.interrupted) {
                sendSafe({type: 'interrupted'});
              }
              if (serverContent?.inputTranscription?.text) {
                sendSafe({
                  type: 'input_transcript',
                  text: serverContent.inputTranscription.text,
                });
              }
              if (serverContent?.outputTranscription?.text) {
                sendSafe({
                  type: 'output_transcript',
                  text: serverContent.outputTranscription.text,
                });
              }
              for (const part of serverContent?.modelTurn?.parts ?? []) {
                if (part.inlineData?.data) {
                  sendSafe({type: 'audio', data: part.inlineData.data});
                }
              }
              const groundingChunks = (
                serverContent as unknown as {
                  groundingMetadata?: {
                    groundingChunks?: Array<{web?: {uri?: string; title?: string}}>;
                  };
                }
              )?.groundingMetadata?.groundingChunks;
              const sources = extractGroundingSources(groundingChunks);
              if (sources.length > 0) {
                sendSafe({type: 'grounding', sources});
              }
              if (serverContent?.turnComplete) {
                sendSafe({type: 'turn_complete'});
              }

              // Handle Live API tool calls
              const calls = message.toolCall?.functionCalls;
              if (calls && calls.length > 0 && liveSession) {
                for (const call of calls) {
                  const callName = call.name || '';
                  const args = (call.args || {}) as Record<string, unknown>;

                  if (callName === 'get_current_datetime') {
                    liveSession.sendToolResponse({
                      functionResponses: [
                        {
                          id: call.id,
                          name: callName,
                          response: formatCurrentDateTimeForTimezone(timezone),
                        },
                      ],
                    });
                    continue;
                  }

                  if (callName === 'list_reminders') {
                    const includeCompleted = Boolean(args.includeCompleted);
                    const filtered = includeCompleted
                      ? sessionReminders
                      : sessionReminders.filter((r) => !r.completed);
                    liveSession.sendToolResponse({
                      functionResponses: [
                        {
                          id: call.id,
                          name: callName,
                          response: {
                            count: filtered.length,
                            reminders: filtered.map((r) => ({
                              id: r.id,
                              title: r.title,
                              datetimeIso: r.datetimeIso,
                              completed: r.completed,
                            })),
                          },
                        },
                      ],
                    });
                    continue;
                  }

                  // Sensitive actions require explicit user confirmation on the client!
                  const {action, toolResult} = buildPendingActionFromToolCall(
                    callName,
                    args,
                    sessionReminders,
                    'live',
                    call.id
                  );

                  if (action) {
                    sendSafe({type: 'permission_request', action});
                    // Inform Gemini it is awaiting confirmation right now so she speaks naturally asking সোনা to tap Allow!
                    liveSession.sendToolResponse({
                      functionResponses: [
                        {
                          id: call.id,
                          name: callName,
                          response: toolResult,
                        },
                      ],
                    });
                  } else {
                    liveSession.sendToolResponse({
                      functionResponses: [
                        {
                          id: call.id,
                          name: callName,
                          response: toolResult,
                        },
                      ],
                    });
                  }
                }
              }
            },
            onerror: (errEvent) => {
              console.error('[/api/live] Gemini live error:', errEvent);
              sendSafe({
                type: 'error',
                message:
                  'সোনা, রিয়েল-টাইম ভয়েস কানেকশনে একটি সমস্যা হয়েছে। আবার চালু করে দেখো।',
              });
            },
            onclose: () => {
              sendSafe({type: 'closed'});
            },
          },
        });
      };

      try {
        liveSession = await connectLive(true);
      } catch (firstErr) {
        console.warn('[/api/live] Retrying live connect without search tool:', firstErr);
        liveSession = await connectLive(false);
      }

      clientWs.on('message', (rawData) => {
        if (!liveSession || closed) return;
        try {
          const parsed = JSON.parse(rawData.toString()) as {
            type?: string;
            data?: string;
            text?: string;
            reminders?: ReminderItem[];
          };

          if (parsed.type === 'audio' && typeof parsed.data === 'string') {
            liveSession.sendRealtimeInput({
              audio: {data: parsed.data, mimeType: 'audio/pcm;rate=16000'},
            });
          } else if (parsed.type === 'text' && typeof parsed.text === 'string') {
            liveSession.sendRealtimeInput({text: parsed.text.slice(0, 1000)});
          } else if (parsed.type === 'sync_context' && Array.isArray(parsed.reminders)) {
            sessionReminders = parsed.reminders.slice(0, 50);
          }
        } catch (parseErr) {
          console.error('[/api/live] invalid ws message:', parseErr);
        }
      });
    } catch (err) {
      const {message} = formatErrorMessage(err);
      console.error('[/api/live] setup error:', err);
      sendSafe({type: 'error', message});
      clientWs.close();
      return;
    }

    clientWs.on('close', () => {
      closed = true;
      try {
        liveSession?.close();
      } catch {
        // ignore close error
      }
      liveSession = null;
    });
  });

  if (isProduction) {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const {createServer: createViteServer} = await import('vite');
    const isHmrDisabled = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      plugins: isHmrDisabled
        ? [
            {
              name: 'disable-vite-client-ws-when-hmr-off',
              enforce: 'post',
              transform(code, id) {
                if (id.replace(/\\/g, '/').endsWith('/vite/dist/client/client.mjs')) {
                  return code
                    .replace('await wsTransport.connect(handlers);', 'return;')
                    .replace('await wsTransport.disconnect();', 'return;')
                    .replace('wsTransport.send(data);', 'return;');
                }
                return null;
              },
            },
          ]
        : [],
      server: {
        middlewareMode: {server},
        ws: isHmrDisabled ? false : {server},
        hmr: isHmrDisabled ? false : true,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`MAYA AI (মায়া) server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
