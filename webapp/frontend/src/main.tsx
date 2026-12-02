import { lazy, StrictMode, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { MotionConfig } from 'motion/react'
import '@fontsource-variable/manrope'
import '@fontsource-variable/dm-sans'
import './styles/utopia.css'
import './styles/base.css'
import './styles/home.css'
import './styles/flow.css'
import { Home } from './Home'

const Workflow = lazy(() => import('./Workflow').then((m) => ({ default: m.Workflow })))
const ReviewPage = lazy(() => import('./Review').then((m) => ({ default: m.ReviewPage })))
const Evaluation = lazy(() => import('./Evaluation').then((m) => ({ default: m.Evaluation })))

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Suspense fallback={<div className="page-wait" />}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/start" element={<Workflow />} />
            <Route path="/start/:id" element={<Workflow />} />
            <Route path="/review/:reviewId" element={<ReviewPage />} />
            <Route path="/evaluation" element={<Evaluation />} />
            <Route path="*" element={<Home />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </MotionConfig>
  </StrictMode>,
)
