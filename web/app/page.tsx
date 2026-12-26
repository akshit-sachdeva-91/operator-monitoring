"use client";

import { useCallback, useEffect, useState } from "react";
import { Dashboard } from "@/components/Dashboard";
import { Login } from "@/components/Login";
import { api } from "@/lib/api";

export default function Page() {
  const [signedIn, setSignedIn] = useState<boolean | null>(null); // null = still checking
  const signOut = useCallback(() => setSignedIn(false), []);

  useEffect(() => {
    api("/sources").then(() => setSignedIn(true), () => setSignedIn(false));
  }, []);

  if (signedIn === null) return null;
  return signedIn ? <Dashboard onSignedOut={signOut} /> : <Login onSignedIn={() => setSignedIn(true)} />;
}
