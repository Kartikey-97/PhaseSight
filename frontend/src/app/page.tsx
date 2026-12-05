"use client";

import React, { useState, useEffect, useCallback, useRef } from "react";
import type { Asset } from "@/lib/types";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { LiveMonitorView } from "@/components/LiveMonitorView";
import { BatchInspectView } from "@/components/BatchInspectView";
import { AssetsHistoryView } from "@/components/AssetsHistoryView";

const INITIAL_TAB: "live" | "batch" | "assets" =
  process.env.NEXT_PUBLIC_DEMO_MODE === "true" ? "batch" : "live";

export default function Home() {
  const [currentTab, setCurrentTab] = useState<"live" | "batch" | "assets">(INITIAL_TAB);
  const [liveIsV2, setLiveIsV2] = useState<boolean>(false);
  const [batchIsV2, setBatchIsV2] = useState<boolean>(false);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [activeAsset, setActiveAsset] = useState<Asset | null>(null);
  const userClearedAssetRef = useRef<boolean>(false);
  const hasAutoSelectedRef = useRef<boolean>(false);

  const handleSelectActiveAsset = useCallback((asset: Asset | null) => {
    userClearedAssetRef.current = asset === null;
    hasAutoSelectedRef.current = true;
    setActiveAsset(asset);
  }, []);

  const applyLoadedAssets = useCallback((data: Asset[]) => {
    setAssets(data);
    if (data.length > 0 && !hasAutoSelectedRef.current && !userClearedAssetRef.current) {
      hasAutoSelectedRef.current = true;
      setActiveAsset((prev) => prev ?? data[0]);
    } else {
      setActiveAsset((prev) =>
        prev ? (data.find((a) => a.asset_id === prev.asset_id) ?? prev) : null
      );
    }
  }, []);

  const loadAssets = useCallback(async () => {
    try {
      const data = await api.getAssets();
      applyLoadedAssets(data);
    } catch (err) {
      console.error("Failed to load assets:", err);
    }
  }, [applyLoadedAssets]);

  useEffect(() => {
    let cancelled = false;
    api
      .getAssets()
      .then((data) => {
        if (!cancelled) applyLoadedAssets(data);
      })
      .catch((err) => {
        if (!cancelled) console.error("Failed to load assets:", err);
      });
    return () => {
      cancelled = true;
    };
  }, [currentTab, applyLoadedAssets]);

  const isV2Mode =
    currentTab === "live" ? liveIsV2 : currentTab === "batch" ? batchIsV2 : false;

  return (
    <AppShell
      currentTab={currentTab}
      onTabChange={setCurrentTab}
      assets={assets}
      activeAsset={activeAsset}
      onSelectActiveAsset={handleSelectActiveAsset}
      onRefreshAssets={loadAssets}
      isV2Mode={isV2Mode}
    >
      {currentTab === "live" && (
        <LiveMonitorView
          activeAsset={activeAsset}
          onModeChange={(m) => setLiveIsV2(m === "v2_mesh")}
        />
      )}
      {currentTab === "batch" && (
        <BatchInspectView
          assets={assets}
          activeAsset={activeAsset}
          onSelectActiveAsset={handleSelectActiveAsset}
          onRefreshAssets={loadAssets}
          onModeChange={(m) => setBatchIsV2(m === "v2_mesh")}
        />
      )}
      {currentTab === "assets" && (
        <AssetsHistoryView
          assets={assets}
          activeAsset={activeAsset}
          onSelectActiveAsset={handleSelectActiveAsset}
          onRefreshAssets={loadAssets}
        />
      )}
    </AppShell>
  );
}
