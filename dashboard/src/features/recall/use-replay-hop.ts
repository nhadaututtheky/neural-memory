import { useEffect, useMemo, useState } from "react"
import type { RecallTrailStep } from "./recall-trail"

const STEP_MS = 250

/** How far along the trail to draw. Reduced motion jumps to the last hop. */
export function useReplayHop(
  trail: RecallTrailStep[] | null,
  reducedMotion: boolean,
): number {
  const trailKey = useMemo(
    () => trail?.map((step) => `${step.id}:${step.hop}`).join("|") ?? "",
    [trail],
  )
  const maxHop = useMemo(
    () => trail?.reduce((max, step) => Math.max(max, step.hop), 0) ?? 0,
    [trail],
  )
  const [play, setPlay] = useState({ key: "", hop: 0 })
  const playedHop = play.key === trailKey ? play.hop : 0

  useEffect(() => {
    if (!trail?.length || reducedMotion) return
    let hop = 0
    const timer = setInterval(() => {
      hop += 1
      setPlay({ key: trailKey, hop })
      if (hop >= maxHop) clearInterval(timer)
    }, STEP_MS)
    return () => clearInterval(timer)
  }, [trail, reducedMotion, maxHop, trailKey])

  if (!trail?.length || reducedMotion) return maxHop
  return playedHop
}
