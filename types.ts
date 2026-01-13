
export interface Point {
  x: number;
  y: number;
}

export interface Obstacle {
  x: number;
  y: number;
  size: number;
}

export interface Reward {
  x: number;
  y: number;
  id: number;
}

export interface SensorData {
  distance: number;
  type: number; // -1: wall, -0.3: obstacle, 1.0: reward, 0: empty
  hit: number; // 0 or 1
}

export interface AgentState {
  x: number;
  y: number;
  angle: number;
  speed: number;
  angularVelocity: number;
  isDead: boolean;
  sensors: SensorData[];
  rewardsCollected: number;
  stepsAlive: number;
  collectedRewardIds: number[];
}

export interface Experience {
  observation: number[];
  action: number;
  reward: number;
  value: number;
  logProb: number;
  done: boolean;
}

export interface CurriculumStage {
  level: number;
  obstacles: number;
  rewards: number;
  threshold: number;
  minSuccessRate: number;
}

export type AppMode = 'TRAINING' | 'TESTING' | 'DESIGNER';
export type DesignTool = 'OBSTACLE' | 'REWARD' | 'DELETE';

export interface TelemetryStats {
  steps: number;
  currentReward: number;
  level: number;
  collected: number;
  avgReward: number;
  avgSurvival: number;
  avgSuccess: number;
  bufferProgress: number;
  tensorCount: number;
  successRate: number;
}
