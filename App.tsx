
import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Settings, Play, Pause, RotateCcw, Microscope, Map, Plus, Trash2, Save, Upload, Download, Zap, Brain, Activity, Target, Loader2, TrendingUp, FlaskConical, ShieldAlert, CheckCircle2, FileUp } from 'lucide-react';
import { CONFIG } from './config';
import { PPOAgent } from './engine/PPOAgent';
import { Simulator } from './engine/Simulator';
import { Experience, TelemetryStats, AppMode, DesignTool } from './types';

declare const tf: any;

const App: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [mode, setMode] = useState<AppMode>('TRAINING');
  const [designTool, setDesignTool] = useState<DesignTool>('REWARD');
  const [isRunning, setIsRunning] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [testComplete, setTestComplete] = useState(false);
  const [stats, setStats] = useState<TelemetryStats>({
    steps: 0, currentReward: 0, level: 1, collected: 0,
    avgReward: 0, avgSurvival: 0, avgSuccess: 0,
    bufferProgress: 0, tensorCount: 0, successRate: 0
  });

  const agentRef = useRef<PPOAgent>(null);
  const simRef = useRef<Simulator>(null);
  const bufferRef = useRef<Experience[]>([]);
  const requestRef = useRef<number>(0);
  const isRunningRef = useRef(isRunning);
  const statsHistoryRef = useRef({ rewards: [] as number[], survival: [] as number[], success: [] as number[] });

  // Sync ref for async closures
  useEffect(() => {
    isRunningRef.current = isRunning;
  }, [isRunning]);

  // Init
  useEffect(() => {
    agentRef.current = new PPOAgent(42, 3);
    simRef.current = new Simulator();
    
    const savedBrain = localStorage.getItem('ppo-brain');
    if (savedBrain) agentRef.current.importWeights(savedBrain);
    
    const savedMap = localStorage.getItem('ppo-map');
    if (savedMap) {
      try {
        simRef.current.importMap(savedMap);
      } catch (e) {
        console.warn("Could not load saved map from localStorage");
      }
    }

    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, []);

  const update = useCallback(async () => {
    if (!isRunningRef.current || !agentRef.current || !simRef.current) return;

    const agents = simRef.current.getAgents();
    const currentActions: number[] = [];
    const stepExperiences: Experience[] = [];

    // Inference Phase
    for (let i = 0; i < agents.length; i++) {
      const agent = agents[i];
      if (agent.isDead) {
        currentActions.push(2); 
        continue;
      }
      
      const obs = simRef.current.getAgentObservation(agent);
      const { action, value, logProb } = agentRef.current.getAction(obs, mode === 'TESTING');
      currentActions.push(action);

      if (mode === 'TRAINING') {
        stepExperiences[i] = { observation: obs, action, value, logProb, reward: 0, done: false };
      }
    }

    // Step Physics
    const { rewards, states, dones, allCollected } = simRef.current.step(currentActions);

    if (allCollected) {
      setIsRunning(false);
      setTestComplete(true);
      draw();
      return;
    }

    if (mode === 'TRAINING') {
      for (let i = 0; i < agents.length; i++) {
        if (stepExperiences[i]) {
          stepExperiences[i].reward = rewards[i];
          stepExperiences[i].done = dones[i];
          bufferRef.current.push(stepExperiences[i]);
        }
      }

      if (bufferRef.current.length >= CONFIG.ROLLOUT_STEPS) {
        setIsTraining(true);
        await agentRef.current.train(bufferRef.current);
        bufferRef.current = [];
        simRef.current.resetDeadAgents();
        setIsTraining(false);
        
        if (!isRunningRef.current) {
          draw();
          return; 
        }
      }
    }

    const aliveCount = agents.filter(a => !a.isDead).length;
    if (aliveCount === 0 && !allCollected) {
       simRef.current.resetDeadAgents();
    }

    if (requestRef.current % 10 === 0) {
      const avgReward = rewards.reduce((a, b) => a + b, 0) / (rewards.length || 1);
      statsHistoryRef.current.rewards.push(avgReward);
      if (statsHistoryRef.current.rewards.length > 100) statsHistoryRef.current.rewards.shift();
      
      setStats(prev => ({
        ...prev,
        steps: agentRef.current!.getSteps(),
        currentReward: agents[0]?.rewardsCollected || 0,
        level: simRef.current!.getLevel() + 1,
        collected: agents[0]?.rewardsCollected || 0,
        avgReward: statsHistoryRef.current.rewards.reduce((a, b) => a + b, 0) / statsHistoryRef.current.rewards.length,
        bufferProgress: mode === 'TRAINING' ? (bufferRef.current.length / CONFIG.ROLLOUT_STEPS) * 100 : 0,
        tensorCount: tf.memory().numTensors,
        successRate: simRef.current!.getSuccessRate()
      }));
    }

    draw();
    requestRef.current = requestAnimationFrame(update);
  }, [mode]);

  useEffect(() => {
    if (isRunning) {
      requestRef.current = requestAnimationFrame(update);
    } else {
      cancelAnimationFrame(requestRef.current);
      draw();
    }
  }, [isRunning, update]);

  const draw = () => {
    const canvas = canvasRef.current;
    if (!canvas || !simRef.current) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = CONFIG.COLORS.BG;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.strokeStyle = CONFIG.COLORS.GRID;
    ctx.lineWidth = 1;
    for (let x = 0; x < canvas.width; x += 50) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
    }
    for (let y = 0; y < canvas.height; y += 50) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
    }

    const agents = simRef.current.getAgents();
    const rewards = simRef.current.getRewards();
    for (const r of rewards) {
      const claimCount = agents.filter(a => a.collectedRewardIds.includes(r.id)).length;
      ctx.beginPath();
      ctx.arc(r.x, r.y, CONFIG.REWARD_RADIUS, 0, Math.PI * 2);
      ctx.fillStyle = CONFIG.COLORS.REWARD + '44';
      ctx.fill();
      ctx.strokeStyle = CONFIG.COLORS.REWARD;
      ctx.lineWidth = 2;
      ctx.stroke();
      
      if (mode !== 'TESTING') {
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 10px Inter';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(claimCount.toString(), r.x, r.y);
      }
    }

    const obstacles = simRef.current.getObstacles();
    for (const o of obstacles) {
      ctx.fillStyle = CONFIG.COLORS.OBSTACLE;
      ctx.fillRect(o.x - o.size / 2, o.y - o.size / 2, o.size, o.size);
      ctx.strokeStyle = '#fff2';
      ctx.strokeRect(o.x - o.size / 2, o.y - o.size / 2, o.size, o.size);
    }

    agents.forEach((agent, i) => {
      if (agent.isDead) return;

      if (i === 0 || mode === 'TESTING') {
        const startAngle = agent.angle - CONFIG.SENSOR_ARC / 2;
        const step = CONFIG.SENSOR_ARC / (CONFIG.SENSOR_COUNT - 1);
        agent.sensors.forEach((s, si) => {
          const angle = startAngle + si * step;
          ctx.beginPath();
          ctx.moveTo(agent.x, agent.y);
          ctx.lineTo(agent.x + Math.cos(angle) * s.distance * CONFIG.SENSOR_LENGTH, agent.y + Math.sin(angle) * s.distance * CONFIG.SENSOR_LENGTH);
          ctx.strokeStyle = s.hit ? CONFIG.COLORS.SENSOR_HIT : CONFIG.COLORS.SENSOR_EMPTY;
          ctx.globalAlpha = 0.3;
          ctx.stroke();
          ctx.globalAlpha = 1.0;
        });
      }

      ctx.save();
      ctx.translate(agent.x, agent.y);
      ctx.rotate(agent.angle);
      ctx.shadowBlur = 10;
      ctx.shadowColor = CONFIG.COLORS.AGENT;
      ctx.fillStyle = i === 0 ? CONFIG.COLORS.AGENT : CONFIG.COLORS.AGENT + '44';
      ctx.fillRect(-CONFIG.AGENT_SIZE.w/2, -CONFIG.AGENT_SIZE.h/2, CONFIG.AGENT_SIZE.w, CONFIG.AGENT_SIZE.h);
      ctx.restore();
    });
    
    ctx.strokeStyle = mode === 'DESIGNER' ? '#f472b6' : mode === 'TESTING' ? '#fbbf24' : '#3b82f6';
    ctx.lineWidth = 4;
    ctx.strokeRect(0, 0, canvas.width, canvas.height);
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (mode !== 'DESIGNER' || !simRef.current) return;
    const rect = canvasRef.current!.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (designTool === 'REWARD') simRef.current.addReward(x, y);
    if (designTool === 'OBSTACLE') simRef.current.addObstacle(x, y);
    if (designTool === 'DELETE') simRef.current.removeAt(x, y);
    draw();
  };

  const toggleTestMode = () => {
    if (mode === 'TESTING') {
      setMode('TRAINING');
      setIsRunning(false);
      setTestComplete(false);
      simRef.current?.resetLevel();
    } else {
      setMode('TESTING');
      setIsRunning(false);
      setTestComplete(false);
      simRef.current?.startTestSession();
    }
  };

  const exportBrain = async () => {
    if (!agentRef.current) return;
    const json = await agentRef.current.exportWeights();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ppo-brain.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 100);
  };

  const importBrain = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        agentRef.current!.importWeights(ev.target?.result as string);
        alert('Brain loaded successfully');
      } catch (err) {
        alert("Error loading brain file.");
      }
    };
    reader.readAsText(file);
    e.target.value = ''; // Reset for same-file re-import
  };

  const exportMap = () => {
    if (!simRef.current) return;
    const json = simRef.current.exportMap();
    // Also save to localStorage for persistence
    localStorage.setItem('ppo-map', json);
    
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ppo-map.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 100);
  };

  const importMapFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !simRef.current) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const content = ev.target?.result as string;
        simRef.current!.importMap(content);
        localStorage.setItem('ppo-map', content);
        draw();
        alert('Map imported successfully');
      } catch (err) {
        alert("Invalid map file format.");
      }
    };
    reader.readAsText(file);
    e.target.value = ''; // Reset
  };

  const currentLevelConfig = CONFIG.CURRICULUM[stats.level - 1];

  return (
    <div className="flex h-screen bg-[#0f172a] text-slate-200 overflow-hidden select-none">
      <div className="w-72 bg-[#1e293b]/50 border-r border-slate-800 p-6 flex flex-col gap-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 bg-indigo-600 rounded-lg flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Zap className="text-white fill-white" size={20} />
          </div>
          <div>
            <h1 className="font-bold text-lg tracking-tight">PPO DRIVE</h1>
            <p className="text-[10px] font-semibold text-slate-500 tracking-widest uppercase">Actor-Critic Engine</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <button 
            onClick={toggleTestMode}
            className={`flex items-center justify-center gap-2 py-2 px-3 rounded-md text-xs font-semibold transition-all ${mode === 'TESTING' ? 'bg-amber-600 text-white shadow-lg shadow-amber-500/30' : 'bg-slate-800 hover:bg-slate-700'}`}
          >
            <FlaskConical size={14} /> {mode === 'TESTING' ? 'SAIR TESTE' : 'TESTAR AGENTE'}
          </button>
          <button 
            onClick={() => { setMode('DESIGNER'); setIsRunning(false); setTestComplete(false); }}
            className={`flex items-center justify-center gap-2 py-2 px-3 rounded-md text-xs font-semibold transition-all ${mode === 'DESIGNER' ? 'bg-pink-600 text-white shadow-lg shadow-pink-500/30' : 'bg-slate-800 hover:bg-slate-700'}`}
          >
            <Map size={14} /> DESIGNER
          </button>
        </div>

        <div className="flex flex-col gap-4">
          <div className={`bg-slate-900/50 p-3 rounded-lg border border-slate-800 transition-all ${isTraining ? 'ring-1 ring-indigo-500/50' : ''}`}>
            <div className="flex justify-between items-center mb-2">
              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Experience Buffer</span>
              <span className="text-xs font-mono text-indigo-400">{mode === 'TRAINING' ? `${bufferRef.current.length} / 1024` : 'OFFLINE'}</span>
            </div>
            <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div className={`h-full bg-indigo-500 transition-all duration-300 ${isTraining ? 'animate-pulse' : ''}`} style={{ width: `${stats.bufferProgress}%` }}></div>
            </div>
          </div>

          <div className="bg-slate-900/50 p-3 rounded-lg border border-slate-800">
            <div className="flex justify-between items-center mb-2">
              <div className="flex items-center gap-1.5">
                <TrendingUp size={10} className="text-emerald-400" />
                <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Career Mastery</span>
              </div>
              <span className="text-xs font-mono text-emerald-400">{(stats.successRate * 100).toFixed(0)}%</span>
            </div>
            <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden relative">
              <div className="h-full bg-emerald-500 transition-all duration-500" style={{ width: `${stats.successRate * 100}%` }}></div>
              <div className="absolute top-0 bottom-0 border-l border-white/30" style={{ left: `${(currentLevelConfig?.minSuccessRate || 0) * 100}%` }}></div>
            </div>
          </div>
        </div>

        {mode === 'TESTING' && (
          <div className="bg-amber-900/20 border border-amber-500/30 p-4 rounded-xl flex flex-col gap-2">
            <div className="flex items-center gap-2 text-amber-400">
              <ShieldAlert size={16} />
              <span className="text-[10px] font-bold uppercase tracking-widest">Test Mode</span>
            </div>
            <p className="text-[10px] text-slate-400 leading-relaxed">
              Single agent evaluation. Rewards are deleted on collection. Training is fully disabled.
            </p>
          </div>
        )}

        {mode === 'DESIGNER' ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-3 gap-2">
              <button onClick={() => setDesignTool('REWARD')} className={`p-2 rounded border flex flex-col items-center gap-1 transition-all ${designTool === 'REWARD' ? 'bg-indigo-600 border-indigo-400' : 'bg-slate-800 border-slate-700'}`}>
                <Plus size={14} /> <span className="text-[8px] font-bold uppercase">Reward</span>
              </button>
              <button onClick={() => setDesignTool('OBSTACLE')} className={`p-2 rounded border flex flex-col items-center gap-1 transition-all ${designTool === 'OBSTACLE' ? 'bg-amber-600 border-amber-400' : 'bg-slate-800 border-slate-700'}`}>
                <Plus size={14} /> <span className="text-[8px] font-bold uppercase">Obstacle</span>
              </button>
              <button onClick={() => setDesignTool('DELETE')} className={`p-2 rounded border flex flex-col items-center gap-1 transition-all ${designTool === 'DELETE' ? 'bg-red-600 border-red-400' : 'bg-slate-800 border-slate-700'}`}>
                <Trash2 size={14} /> <span className="text-[8px] font-bold uppercase">Delete</span>
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button onClick={exportMap} className="flex flex-col items-center gap-1 p-3 bg-emerald-900/30 hover:bg-emerald-800/40 rounded-lg border border-emerald-500/30 transition-all">
                <Download size={18} className="text-emerald-400" />
                <span className="text-[8px] font-bold uppercase text-emerald-300">Save Map</span>
              </button>
              <label className="flex flex-col items-center gap-1 p-3 bg-indigo-900/30 hover:bg-indigo-800/40 rounded-lg border border-indigo-500/30 transition-all cursor-pointer">
                <FileUp size={18} className="text-indigo-400" />
                <span className="text-[8px] font-bold uppercase text-indigo-300">Import Map</span>
                <input type="file" className="hidden" accept=".json" onChange={importMapFile} />
              </label>
            </div>
            <button onClick={() => { simRef.current!.clearMap(); draw(); }} className="w-full flex items-center justify-center gap-2 p-2 bg-red-800 hover:bg-red-700 rounded-md text-xs font-bold transition-all"><Trash2 size={14}/> Clear Canvas</button>
          </div>
        ) : (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-2 gap-2">
              <button onClick={() => agentRef.current!.exportWeights().then(w => { localStorage.setItem('ppo-brain', w); alert('Saved agent weights!'); })} className="flex flex-col items-center gap-1 p-3 bg-emerald-900/30 hover:bg-emerald-800/40 rounded-lg border border-emerald-500/30 transition-all">
                <Save size={18} className="text-emerald-400" />
                <span className="text-[8px] font-bold uppercase text-emerald-300">Save Brain</span>
              </button>
              <button onClick={() => { const b = localStorage.getItem('ppo-brain'); if (b) { agentRef.current!.importWeights(b); alert('Brain loaded!'); } }} className="flex flex-col items-center gap-1 p-3 bg-indigo-900/30 hover:bg-indigo-800/40 rounded-lg border border-indigo-500/30 transition-all">
                <RotateCcw size={18} className="text-indigo-400" />
                <span className="text-[8px] font-bold uppercase text-indigo-300">Load Brain</span>
              </button>
              <button onClick={exportBrain} className="flex flex-col items-center gap-1 p-3 bg-amber-900/30 hover:bg-amber-800/40 rounded-lg border border-amber-500/30 transition-all">
                <Download size={18} className="text-amber-400" />
                <span className="text-[8px] font-bold uppercase text-amber-300">Export Brain</span>
              </button>
              <label className="flex flex-col items-center gap-1 p-3 bg-sky-900/30 hover:bg-sky-800/40 rounded-lg border border-sky-500/30 transition-all cursor-pointer">
                <Upload size={18} className="text-sky-400" />
                <span className="text-[8px] font-bold uppercase text-sky-300">Import Brain</span>
                <input type="file" className="hidden" accept=".json" onChange={importBrain} />
              </label>
            </div>

            <div className="flex flex-col items-center justify-center p-6 bg-slate-900/80 rounded-xl border border-slate-700 relative overflow-hidden">
               <div className="absolute top-0 right-0 w-16 h-16 bg-indigo-500/10 rounded-full -translate-y-1/2 translate-x-1/2 blur-2xl"></div>
               <span className="text-[10px] font-bold text-slate-500 mb-1 uppercase tracking-tighter">Current Level</span>
               <div className="text-4xl font-bold text-indigo-400 mono">L{stats.level}</div>
            </div>
          </div>
        )}

        <button 
          disabled={isTraining || testComplete}
          onClick={() => { if (mode === 'DESIGNER') setMode('TRAINING'); setIsRunning(!isRunning); }}
          className={`mt-auto flex items-center justify-center gap-3 py-4 rounded-xl font-bold transition-all shadow-xl disabled:opacity-50 disabled:cursor-not-allowed ${isRunning ? 'bg-amber-600 hover:bg-amber-500 shadow-amber-900/20' : 'bg-emerald-600 hover:bg-emerald-500 shadow-emerald-900/20'}`}
        >
          {isTraining ? <><Loader2 className="animate-spin" size={20} /> OTIMIZANDO...</> : isRunning ? <><Pause size={20} /> PAUSAR</> : <><Play size={20} /> {mode === 'TESTING' ? 'INICIAR TESTE' : 'INICIAR PPO'}</>}
        </button>
        {testComplete && (
          <button 
            onClick={() => { setTestComplete(false); simRef.current?.startTestSession(); setIsRunning(true); }}
            className="mt-2 flex items-center justify-center gap-2 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-bold"
          >
            REINICIAR TESTE
          </button>
        )}
      </div>

      <div className="flex-1 flex flex-col">
        <div className="h-20 border-b border-slate-800 bg-[#1e293b]/30 px-8 flex items-center justify-between">
          <div className="flex items-center gap-10">
            <div className="flex flex-col">
              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Total Steps</span>
              <span className="text-2xl font-bold mono text-emerald-400 tracking-tight">{stats.steps.toLocaleString()}</span>
            </div>
            <div className="flex flex-col">
              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">{mode === 'TESTING' ? 'Collected' : 'Agent Progress'}</span>
              <span className="text-2xl font-bold mono text-blue-400 tracking-tight">{stats.currentReward} / {simRef.current?.getRewards().length ? (stats.currentReward + simRef.current.getRewards().length) : stats.currentReward}</span>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-4 bg-slate-900/50 py-2 px-6 rounded-full border border-slate-800">
            <div className="flex items-center gap-2">
               <Brain size={14} className="text-indigo-400" />
               <span className="text-[10px] font-bold tracking-widest text-slate-400 uppercase">
                 {mode === 'TESTING' ? 'EVALUATION ENGINE' : 'PPO DUAL-AGENT SWARM'}
               </span>
            </div>
          </div>

          <button onClick={() => { simRef.current?.resetLevel(); draw(); setTestComplete(false); }} className="w-10 h-10 rounded-full border border-slate-700 flex items-center justify-center hover:bg-slate-800 transition-colors">
            <RotateCcw size={18} />
          </button>
        </div>

        <div className="flex-1 relative flex items-center justify-center p-8 bg-black/20">
          <div className="relative group overflow-hidden rounded shadow-2xl">
            <canvas 
              ref={canvasRef} 
              width={CONFIG.CANVAS_WIDTH} 
              height={CONFIG.CANVAS_HEIGHT} 
              onClick={handleCanvasClick}
              className={`transition-all ${mode === 'DESIGNER' ? 'cursor-crosshair ring-2 ring-pink-500/50' : mode === 'TESTING' ? 'ring-2 ring-amber-500/50' : 'cursor-default ring-2 ring-indigo-500/30'}`}
            />
            {isTraining && (
               <div className="absolute inset-0 bg-slate-900/60 backdrop-blur-[2px] flex flex-col items-center justify-center border-2 border-indigo-500/50">
                  <div className="relative">
                    <Brain className="text-indigo-400 mb-4 animate-pulse" size={64} />
                    <Loader2 className="text-indigo-500 absolute -top-2 -right-2 animate-spin" size={24} />
                  </div>
                  <h3 className="text-xl font-bold text-white tracking-widest uppercase">Optimizing Strategy</h3>
               </div>
            )}
            {mode === 'TESTING' && !testComplete && !isRunning && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/40 backdrop-blur-sm">
                <div className="bg-slate-800 p-8 rounded-2xl border border-amber-500/30 flex flex-col items-center gap-4 shadow-2xl">
                  <FlaskConical className="text-amber-400" size={48} />
                  <h2 className="text-2xl font-bold uppercase tracking-widest">Pronto para Teste</h2>
                  <p className="text-slate-400 text-sm text-center max-w-xs">Clique no botão iniciar para validar o cérebro treinado neste mapa.</p>
                  <button onClick={() => setIsRunning(true)} className="bg-amber-600 px-8 py-3 rounded-xl font-bold hover:bg-amber-500 transition-all">COMEÇAR</button>
                </div>
              </div>
            )}
            {testComplete && (
              <div className="absolute inset-0 flex items-center justify-center bg-emerald-900/60 backdrop-blur-md">
                <div className="bg-slate-900 p-10 rounded-3xl border border-emerald-500 flex flex-col items-center gap-6 shadow-[0_0_50px_rgba(16,185,129,0.3)]">
                  <div className="w-20 h-20 bg-emerald-500 rounded-full flex items-center justify-center">
                    <CheckCircle2 size={48} className="text-white" />
                  </div>
                  <div className="text-center">
                    <h2 className="text-3xl font-bold text-white uppercase tracking-tighter mb-2">Missão Cumprida!</h2>
                    <p className="text-emerald-200/70 text-sm">O agente coletou todas as recompensas com sucesso.</p>
                  </div>
                  <button 
                    onClick={() => { setTestComplete(false); simRef.current?.startTestSession(); setIsRunning(true); }}
                    className="w-full bg-emerald-500 py-4 rounded-xl font-black text-sm tracking-widest hover:bg-emerald-400 hover:scale-105 transition-all shadow-lg"
                  >
                    TESTAR NOVAMENTE
                  </button>
                </div>
              </div>
            )}
            {mode === 'TESTING' && isRunning && (
              <div className="absolute top-4 left-4 bg-amber-600/90 text-white text-[10px] font-bold px-3 py-1 rounded-full animate-pulse uppercase tracking-widest border border-white/20">
                LIVE TEST ACTIVE
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default App;
