import { useState } from "react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { api } from "@/api/client"

interface FeedbackResponse {
  neuron_id: string
  verdict: "wrong" | "right"
  ranking: "stored_only" | "free_instruction_score"
  success_rate: number | null
}

export function RecallVerdict({ neuronId }: { neuronId: string }) {
  const { t } = useTranslation()
  const queryClient = useQueryClient()
  const [note, setNote] = useState<string | null>(null)
  const mutation = useMutation({
    mutationFn: (verdict: "wrong" | "right") =>
      api.post<FeedbackResponse>(
        `/api/dashboard/neuron/${encodeURIComponent(neuronId)}/recall-feedback`,
        { verdict },
      ),
    onSuccess: (data) => {
      setNote(
        data.ranking === "free_instruction_score"
          ? t("memory.feedbackRanked")
          : t("memory.feedbackStored"),
      )
      void queryClient.invalidateQueries({ queryKey: ["graph"] })
      void queryClient.invalidateQueries({ queryKey: ["dashboard", "neuron", neuronId] })
    },
  })

  return (
    <div className="space-y-2">
      <p className="text-sm text-muted-foreground">{t("memory.feedbackHint")}</p>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          className="h-11 rounded-lg border border-border px-3 text-sm sm:h-9"
          disabled={mutation.isPending}
          onClick={() => mutation.mutate("wrong")}
        >
          {t("memory.feedbackWrong")}
        </button>
        <button
          type="button"
          className="h-11 rounded-lg border border-border px-3 text-sm sm:h-9"
          disabled={mutation.isPending}
          onClick={() => mutation.mutate("right")}
        >
          {t("memory.feedbackRight")}
        </button>
      </div>
      {mutation.isError && (
        <p className="text-sm text-destructive">{t("memory.feedbackError")}</p>
      )}
      {note && <p className="text-sm text-muted-foreground">{note}</p>}
    </div>
  )
}
