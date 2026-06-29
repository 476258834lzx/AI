import { AppShell } from './components/AppShell';
import { ActionPanel } from './components/ActionPanel';
import { ControlPanel } from './components/ControlPanel';
import { LogTabs } from './components/LogTabs';
import { useGameController } from './hooks/useGameController';

function App() {
  const controller = useGameController();

  return (
    <AppShell snapshot={controller.snapshot}>
      <ControlPanel controller={controller} />
      <ActionPanel controller={controller} />
      <LogTabs controller={controller} />
    </AppShell>
  );
}

export default App;
