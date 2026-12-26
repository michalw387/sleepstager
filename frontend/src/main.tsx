import '@fontsource-variable/atkinson-hyperlegible-next/wght.css'
import './index.css'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { apiSource, demoSource } from './source'

const source = import.meta.env.MODE === 'demo' ? demoSource : apiSource

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App source={source} />
  </StrictMode>,
)
