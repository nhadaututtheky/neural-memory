import { placeByTopic } from "./place"

const ids: string[] = []
const topics: (string | null)[] = []

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<{ ids: string[]; topics: (string | null)[] }>) => void) | null
  postMessage: (data: unknown, transfer: Transferable[]) => void
}

scope.onmessage = (event) => {
  ids.push(...event.data.ids)
  topics.push(...event.data.topics)
  const positions = placeByTopic(ids, topics)
  scope.postMessage({ positions, count: ids.length }, [positions.buffer])
}
