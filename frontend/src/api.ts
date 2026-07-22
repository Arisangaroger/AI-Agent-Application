export interface AgentInfo {
  role: string
  name: string
  description: string
  capabilities: string[]
  icon: string
  color: string
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system' | 'tool'
  content: string
  agent?: string
  tool_name?: string
  timestamp?: string
}

export interface SessionInfo {
  id: string
  title: string
  created_at: string
  message_count: number
  last_agent?: string
}

export interface StreamEvent {
  type: string
  data: Record<string, unknown>
}

export interface HealthInfo {
  status: string
  version: string
  mock_mode: boolean
  agents_available: number
}

const API_BASE = '/api'

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${API_BASE}/health`)
  return res.json()
}

export async function fetchAgents(): Promise<AgentInfo[]> {
  const res = await fetch(`${API_BASE}/agents`)
  return res.json()
}

export async function fetchSessions(): Promise<SessionInfo[]> {
  const res = await fetch(`${API_BASE}/sessions`)
  return res.json()
}

export async function fetchMessages(sessionId: string): Promise<ChatMessage[]> {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/messages`)
  return res.json()
}

export async function createSession(): Promise<{ session_id: string }> {
  const res = await fetch(`${API_BASE}/sessions`, { method: 'POST' })
  return res.json()
}

export async function deleteSession(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/sessions/${sessionId}`, { method: 'DELETE' })
}

export async function sendMessage(
  message: string,
  sessionId?: string,
  preferredAgent?: string,
): Promise<{ session_id: string; response: string; agents_used: string[] }> {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      session_id: sessionId,
      preferred_agent: preferredAgent,
      stream: false,
    }),
  })
  return res.json()
}

export function streamMessage(
  message: string,
  sessionId: string | undefined,
  preferredAgent: string | undefined,
  onEvent: (event: StreamEvent) => void,
): { abort: () => void; promise: Promise<string> } {
  const controller = new AbortController()

  const promise = (async () => {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        preferred_agent: preferredAgent,
        stream: true,
      }),
      signal: controller.signal,
    })

    const reader = res.body!.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let fullResponse = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const event: StreamEvent = JSON.parse(line.slice(6))
            onEvent(event)
            if (event.type === 'token') {
              fullResponse += (event.data.content as string) || ''
            }
            if (event.type === 'done') {
              fullResponse = (event.data.response as string) || fullResponse
            }
          } catch {
            /* skip malformed */
          }
        }
      }
    }

    return fullResponse
  })()

  return { abort: () => controller.abort(), promise }
}
