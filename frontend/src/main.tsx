import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { LazyMotion, MotionConfig } from "motion/react"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Toaster } from "@/components/ui/sonner"
import App from "./App"
import "./index.css"

const client = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } })

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={client}>
      {/* reducedMotion="user": Motion drops transform animations for people who ask for less motion, keeps opacity */}
      <MotionConfig reducedMotion="user">
        {/* strict: only the small `m` components are allowed, so the full Motion bundle never sneaks into the first load */}
        <LazyMotion strict features={() => import("./lib/motion-features").then((r) => r.default)}>
        <TooltipProvider delay={300}>
          <App />
          <Toaster position="bottom-center" offset={110} />
        </TooltipProvider>
        </LazyMotion>
      </MotionConfig>
    </QueryClientProvider>
  </StrictMode>,
)
