import { useEffect } from 'react'
import Lenis from 'lenis'

/** Eases wheel scrolling and in-page links. Touch keeps its native momentum; reduced motion turns it off. */
export function useSmoothScroll() {
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const root = document.documentElement
    const before = root.style.scrollBehavior
    root.style.scrollBehavior = 'auto' // the CSS easing would fight this one
    // Lenis already subtracts the page's scroll-padding for the sticky bar
    const lenis = new Lenis({ autoRaf: true, lerp: 0.1, anchors: true })
    return () => {
      lenis.destroy()
      root.style.scrollBehavior = before
    }
  }, [])
}
