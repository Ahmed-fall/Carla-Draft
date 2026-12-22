"use client";

import { keepPreviousData, useQueries, useQuery } from "@tanstack/react-query";
import { API_URL, detectSource, FAKE_RUN, getCollection, getFrame, getInterventions, getPrediction, type Collections } from "./api";

export function useSource() {
  return useQuery({
    queryKey: ["source"],
    queryFn: detectSource,
    refetchInterval: API_URL ? 15_000 : false,
    staleTime: API_URL ? 10_000 : Infinity,
  }).data;
}

export function useCollection<K extends keyof Collections>(name: K) {
  const src = useSource();
  return useQuery({ queryKey: [name, src], queryFn: () => getCollection(src!, name), enabled: !!src });
}

/** True when the numbers on screen come from seed_fake rather than a model run. Assumed true until we know. */
export function useSimulated() {
  const profile = useCollection("profile");
  if (profile.data) return profile.data.source_run === FAKE_RUN;
  return !profile.isError;
}

export function useFrame(id: string) {
  const src = useSource();
  return useQuery({ queryKey: ["frame", id, src], queryFn: () => getFrame(src!, id), enabled: !!src });
}

export function usePrediction(id: string, method: string, rho: number) {
  const src = useSource();
  return useQuery({
    queryKey: ["prediction", id, src, method, rho],
    queryFn: () => getPrediction(src!, id, method, rho),
    enabled: !!src,
    placeholderData: keepPreviousData,
  });
}

export function usePredictions(id: string, picks: { method: string; rho: number }[]) {
  const src = useSource();
  return useQueries({
    queries: picks.map(({ method, rho }) => ({
      queryKey: ["prediction", id, src, method, rho],
      queryFn: () => getPrediction(src!, id, method, rho),
      enabled: !!src,
    })),
  });
}

export function useInterventions(id: string) {
  const src = useSource();
  return useQuery({ queryKey: ["interventions", id, src], queryFn: () => getInterventions(src!, id), enabled: !!src });
}
