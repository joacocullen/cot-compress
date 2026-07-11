import CodeMirror from '@uiw/react-codemirror'
import { python } from '@codemirror/lang-python'
import { EditorView } from '@codemirror/view'

// Usa las custom properties de index.css en vez de colores fijos, para que
// el editor seguí el tema claro/oscuro de la página sin un theme aparte.
const editorTheme = EditorView.theme({
  '&': {
    backgroundColor: 'var(--thinking-bg)',
    color: 'var(--ink)',
    fontSize: '0.82rem',
    border: '1px solid var(--rule)',
    borderRadius: '6px',
  },
  '.cm-content': {
    fontFamily: 'var(--font-mono)',
    caretColor: 'var(--editor-cursor)',
  },
  '.cm-cursor, .cm-dropCursor': {
    borderLeftColor: 'var(--editor-cursor)',
    borderLeftWidth: '2px',
  },
  '.cm-gutters': {
    backgroundColor: 'var(--thinking-bg)',
    color: 'var(--ink-muted)',
    border: 'none',
  },
  '.cm-activeLine, .cm-activeLineGutter': {
    backgroundColor: 'transparent',
  },
  '&.cm-focused': {
    outline: 'none',
  },
})

interface CodeEditorProps {
  value: string
  onChange: (value: string) => void
}

export function CodeEditor({ value, onChange }: CodeEditorProps) {
  return (
    <CodeMirror
      value={value}
      height="260px"
      theme={editorTheme}
      extensions={[python()]}
      onChange={onChange}
      basicSetup={{ lineNumbers: true, foldGutter: false, highlightActiveLine: false }}
    />
  )
}
