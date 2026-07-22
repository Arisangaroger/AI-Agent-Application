import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import {
  Bot,
  Loader2,
  Menu,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
  Wrench,
  X,
  Zap,
} from 'lucide-react'
import {
  AgentInfo,
  ChatMessage,
  SessionInfo,
  StreamEvent,
  createSession,
  deleteSession,
  fetchAgents,
  fetchHealth,
  fetchMessages,
  fetchSessions,
  streamMessage,
} from './api'
import './App.css'

interface DisplayMessage extends ChatMessage {
  id: string
  isStreaming?: boolean
  activeAgent?: string
  toolActivity?: string[]
}

const AGENT_COLORS: Record<string, string> = {
  researcher: '#0ea5e9',
  analyst: '#8b5cf6',
  coder: '#10b981',
  planner: '#f59e0b',
  writer: '#ec4899',
  orchestrator: '#6366f1',
}

const SUGGESTIONS = [
  'Research AI agent architectures and summarize key patterns',
  'Calculate the compound interest on $10,000 at 5% for 10 years',
  'Write a Python function to find prime numbers',
  'Create a step-by-step plan to build a SaaS product',
  'Analyze this text: "The quick brown fox jumps over the lazy dog"',
]

function App() {
  const [agents, setAgents] = useState<AgentInfo[]>([])
  const [sessions, setSessions] = useState<SessionInfo[]>([])
  const [messages, setMessages] = useState<DisplayMessage[]>([])
  const [sessionId, setSessionId] = useState<string>()
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [selectedAgent, setSelectedAgent] = useState<string>()
  const [mockMode, setMockMode] = useState(true)
  const [activeTab, setActiveTab] = useState<'chat' | 'agents'>('chat')
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    fetchHealth().then((h) => setMockMode(h.mock_mode))
    fetchAgents().then(setAgents)
    fetchSessions().then(setSessions)
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const loadSession = useCallback(async (id: string) => {
    setSessionId(id)
    const msgs = await fetchMessages(id)
    setMessages(
      msgs.map((m, i) => ({
        ...m,
        id: `${id}-${i}`,
      })),
    )
    setActiveTab('chat')
  }, [])

  const handleNewChat = async () => {
    const { session_id } = await createSession()
    setSessionId(session_id)
    setMessages([])
    const updated = await fetchSessions()
    setSessions(updated)
    inputRef.current?.focus()
  }

  const handleDeleteSession = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation()
    await deleteSession(id)
    const updated = await fetchSessions()
    setSessions(updated)
    if (sessionId === id) {
      setSessionId(undefined)
      setMessages([])
    }
  }

  const handleSend = async (text?: string) => {
    const msg = (text || input).trim()
    if (!msg || loading) return

    setInput('')
    setLoading(true)

    const userMsg: DisplayMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: msg,
    }
    const assistantId = `assistant-${Date.now()}`
    const assistantMsg: DisplayMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      isStreaming: true,
      toolActivity: [],
    }

    setMessages((prev) => [...prev, userMsg, assistantMsg])

    let currentSessionId = sessionId
    const toolActivity: string[] = []

    const { promise } = streamMessage(msg, sessionId, selectedAgent, (event: StreamEvent) => {
      if (event.type === 'agent_start') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, activeAgent: event.data.name as string }
              : m,
          ),
        )
      }
      if (event.type === 'tool_call') {
        toolActivity.push(`Using ${event.data.name}...`)
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, toolActivity: [...toolActivity] } : m,
          ),
        )
      }
      if (event.type === 'tool_result') {
        toolActivity.push(`${event.data.name}: done`)
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, toolActivity: [...toolActivity] } : m,
          ),
        )
      }
      if (event.type === 'token') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: m.content + ((event.data.content as string) || '') }
              : m,
          ),
        )
      }
      if (event.type === 'done') {
        currentSessionId = event.data.session_id as string
        setSessionId(currentSessionId)
      }
    })

    try {
      const fullResponse = await promise
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, content: fullResponse || m.content, isStreaming: false, activeAgent: undefined }
            : m,
        ),
      )
      const updated = await fetchSessions()
      setSessions(updated)
    } catch {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, content: 'Something went wrong. Please try again.', isStreaming: false }
            : m,
        ),
      )
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const getAgentInfo = (role?: string) =>
    agents.find((a) => a.role === role)

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
        <div className="sidebar-header">
          <div className="logo">
            <Sparkles size={22} />
            <span>NexusAgent</span>
          </div>
          <button className="icon-btn" onClick={() => setSidebarOpen(false)}>
            <X size={18} />
          </button>
        </div>

        <button className="new-chat-btn" onClick={handleNewChat}>
          <MessageSquarePlus size={18} />
          New Conversation
        </button>

        <div className="sidebar-tabs">
          <button
            className={`tab ${activeTab === 'chat' ? 'active' : ''}`}
            onClick={() => setActiveTab('chat')}
          >
            Chats
          </button>
          <button
            className={`tab ${activeTab === 'agents' ? 'active' : ''}`}
            onClick={() => setActiveTab('agents')}
          >
            Agents
          </button>
        </div>

        {activeTab === 'chat' ? (
          <div className="session-list">
            {sessions.map((s) => (
              <button
                key={s.id}
                className={`session-item ${sessionId === s.id ? 'active' : ''}`}
                onClick={() => loadSession(s.id)}
              >
                <div className="session-info">
                  <span className="session-title">{s.title}</span>
                  <span className="session-meta">
                    {s.message_count} messages
                    {s.last_agent && (
                      <> · {getAgentInfo(s.last_agent)?.icon || '🤖'}</>
                    )}
                  </span>
                </div>
                <button
                  className="icon-btn delete-btn"
                  onClick={(e) => handleDeleteSession(s.id, e)}
                >
                  <Trash2 size={14} />
                </button>
              </button>
            ))}
            {sessions.length === 0 && (
              <p className="empty-text">No conversations yet</p>
            )}
          </div>
        ) : (
          <div className="agent-list">
            {agents.map((agent) => (
              <button
                key={agent.role}
                className={`agent-card ${selectedAgent === agent.role ? 'selected' : ''}`}
                onClick={() =>
                  setSelectedAgent(selectedAgent === agent.role ? undefined : agent.role)
                }
                style={{ '--agent-color': agent.color } as React.CSSProperties}
              >
                <span className="agent-icon">{agent.icon}</span>
                <div>
                  <div className="agent-name">{agent.name}</div>
                  <div className="agent-desc">{agent.description}</div>
                </div>
              </button>
            ))}
          </div>
        )}

        <div className="sidebar-footer">
          {mockMode && (
            <div className="mock-badge">
              <Zap size={14} />
              Demo Mode
            </div>
          )}
        </div>
      </aside>

      {/* Main */}
      <main className="main">
        <header className="topbar">
          {!sidebarOpen && (
            <button className="icon-btn" onClick={() => setSidebarOpen(true)}>
              <Menu size={20} />
            </button>
          )}
          <div className="topbar-title">
            <Bot size={20} />
            <span>
              {selectedAgent
                ? `${getAgentInfo(selectedAgent)?.icon} ${getAgentInfo(selectedAgent)?.name}`
                : 'Auto-Route Agent'}
            </span>
          </div>
          <div className="topbar-status">
            <span className="status-dot" />
            Online
          </div>
        </header>

        <div className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">
                <Sparkles size={48} />
              </div>
              <h1>NexusAgent</h1>
              <p className="welcome-sub">
                Multi-agent AI orchestration platform. Ask anything — the right
                specialist agent will handle your request.
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} className="suggestion" onClick={() => handleSend(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`message ${msg.role} animate-fade-in`}
                >
                  {msg.role === 'assistant' && (
                    <div
                      className="message-avatar"
                      style={{
                        background: msg.activeAgent
                          ? AGENT_COLORS[
                              agents.find((a) => a.name === msg.activeAgent)?.role || ''
                            ] || 'var(--accent)'
                          : 'var(--accent)',
                      }}
                    >
                      {msg.isStreaming ? (
                        <Loader2 size={18} className="spin" />
                      ) : (
                        <Bot size={18} />
                      )}
                    </div>
                  )}
                  <div className="message-body">
                    {msg.activeAgent && msg.isStreaming && (
                      <div className="agent-badge">{msg.activeAgent}</div>
                    )}
                    {msg.toolActivity && msg.toolActivity.length > 0 && msg.isStreaming && (
                      <div className="tool-activity">
                        <Wrench size={14} />
                        {msg.toolActivity[msg.toolActivity.length - 1]}
                      </div>
                    )}
                    <div className="message-content">
                      {msg.role === 'assistant' ? (
                        <ReactMarkdown>{msg.content || (msg.isStreaming ? '▍' : '')}</ReactMarkdown>
                      ) : (
                        msg.content
                      )}
                    </div>
                  </div>
                </div>
              ))}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <div className="input-area">
          <div className="input-wrapper">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask NexusAgent anything..."
              rows={1}
              disabled={loading}
            />
            <button
              className="send-btn"
              onClick={() => handleSend()}
              disabled={!input.trim() || loading}
            >
              {loading ? <Loader2 size={20} className="spin" /> : <Send size={20} />}
            </button>
          </div>
          <p className="input-hint">
            NexusAgent routes your request to specialized agents · Press Enter to send
          </p>
        </div>
      </main>
    </div>
  )
}

export default App
