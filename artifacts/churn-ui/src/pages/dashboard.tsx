import React, { useState } from "react";
import { useChurnHealth, useChurnPredict, type CustomerFeatures, type PredictionResult } from "@/hooks/use-churn";
import { Card, CardContent, CardHeader, CardTitle, Button, Input, Label, Select } from "@/components/ui";
import { Gauge } from "@/components/gauge";
import { ModelInfoPanel } from "@/components/model-info";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, User, CreditCard, Play, Wand2, ShieldAlert, CheckCircle2, AlertTriangle, AlertOctagon } from "lucide-react";

// Initial empty state (or defaults)
const defaultFeatures: CustomerFeatures = {
  age: 35,
  gender: "female",
  region: "moscow",
  preferred_category: "clothing",
  device_type: "mobile",
  payment_method: "card",
  subscription_tier: "standard",
  days_since_registration: 365,
  total_orders: 12,
  total_spent: 45000,
  avg_order_value: 3750,
  last_order_days_ago: 90,
  num_categories_bought: 3,
  num_returns: 1,
  support_tickets: 2,
  discount_usage_rate: 0.3,
  session_count_30d: 8,
  page_views_30d: 45,
};

export default function Dashboard() {
  const { data: healthData, isLoading: healthLoading } = useChurnHealth();
  const predictMutation = useChurnPredict();
  const [formData, setFormData] = useState<CustomerFeatures>(defaultFeatures);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value, type } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: type === "number" || type === "range" ? Number(value) : value,
    }));
  };

  const handlePredict = (e: React.FormEvent) => {
    e.preventDefault();
    predictMutation.mutate(
      { data: formData },
      {
        onSuccess: (res) => {
          setPrediction(res);
        },
      }
    );
  };

  const fillExample = (type: "high" | "low") => {
    if (type === "high") {
      setFormData({
        age: 24, gender: "male", region: "other", preferred_category: "electronics",
        device_type: "desktop", payment_method: "cash_on_delivery", subscription_tier: "free",
        days_since_registration: 60, total_orders: 1, total_spent: 1200, avg_order_value: 1200,
        last_order_days_ago: 55, num_categories_bought: 1, num_returns: 1, support_tickets: 4,
        discount_usage_rate: 0.0, session_count_30d: 0, page_views_30d: 5
      });
    } else {
      setFormData({
        age: 42, gender: "female", region: "moscow", preferred_category: "home",
        device_type: "mobile", payment_method: "card", subscription_tier: "premium",
        days_since_registration: 1200, total_orders: 145, total_spent: 320000, avg_order_value: 2200,
        last_order_days_ago: 5, num_categories_bought: 5, num_returns: 2, support_tickets: 0,
        discount_usage_rate: 0.8, session_count_30d: 25, page_views_30d: 340
      });
    }
  };

  const isModelReady = healthData?.model_loaded === true;

  return (
    <div className="min-h-screen pb-20">
      {/* Header */}
      <header className="sticky top-0 z-50 bg-background/80 backdrop-blur-xl border-b border-white/5">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-20 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary to-accent flex items-center justify-center text-primary-foreground shadow-lg shadow-primary/20">
              <Activity className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-display font-bold text-foreground leading-tight">ChurnAI</h1>
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-widest">E-commerce Predictor</p>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            {!healthLoading && (
              <div className={`px-4 py-1.5 rounded-full text-sm font-medium border flex items-center gap-2 ${
                isModelReady ? 'bg-success/10 text-success border-success/20' : 'bg-warning/10 text-warning border-warning/20'
              }`}>
                <div className={`w-2 h-2 rounded-full ${isModelReady ? 'bg-success animate-pulse' : 'bg-warning'}`} />
                {isModelReady ? 'Model Online' : 'Model Offline'}
              </div>
            )}
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-8">
        {!isModelReady && !healthLoading && (
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="mb-8 p-4 rounded-xl bg-destructive/10 border border-destructive/20 flex items-start gap-3 text-destructive">
            <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5" />
            <div>
              <h3 className="font-semibold">Prediction Model Unavailable</h3>
              <p className="text-sm mt-1 opacity-90">The CatBoost model is not currently loaded in the backend. Please ensure the Python training pipeline has completed successfully.</p>
            </div>
          </motion.div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Column: Form */}
          <div className="lg:col-span-8 space-y-6">
            <form onSubmit={handlePredict}>
              <Card className="border-t-4 border-t-primary">
                <CardHeader className="flex flex-row items-center justify-between border-b border-white/5 pb-4">
                  <div className="flex items-center gap-3">
                    <div className="p-2 rounded-lg bg-white/5">
                      <User className="w-5 h-5 text-primary" />
                    </div>
                    <CardTitle>Customer Profile</CardTitle>
                  </div>
                  <div className="flex gap-2">
                    <Button type="button" variant="outline" size="sm" onClick={() => fillExample("low")} className="text-xs hidden sm:flex">
                      <Wand2 className="w-3 h-3 mr-2" /> Loyal Example
                    </Button>
                    <Button type="button" variant="outline" size="sm" onClick={() => fillExample("high")} className="text-xs">
                      <Wand2 className="w-3 h-3 mr-2" /> Churn Example
                    </Button>
                  </div>
                </CardHeader>
                
                <CardContent className="pt-6 space-y-8">
                  {/* Section 1: Demographics */}
                  <div>
                    <h3 className="text-sm font-semibold text-primary uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-primary/50"></span> Demographics
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
                      <div className="space-y-2">
                        <Label>Age</Label>
                        <Input type="number" name="age" min={18} max={100} required value={formData.age} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Gender</Label>
                        <Select name="gender" value={formData.gender} onChange={handleInputChange}>
                          <option value="female">Female</option>
                          <option value="male">Male</option>
                          <option value="other">Other</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Region</Label>
                        <Select name="region" value={formData.region} onChange={handleInputChange}>
                          <option value="moscow">Moscow</option>
                          <option value="spb">St. Petersburg</option>
                          <option value="novosibirsk">Novosibirsk</option>
                          <option value="ekaterinburg">Ekaterinburg</option>
                          <option value="other">Other</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Subscription</Label>
                        <Select name="subscription_tier" value={formData.subscription_tier} onChange={handleInputChange}>
                          <option value="free">Free</option>
                          <option value="standard">Standard</option>
                          <option value="premium">Premium</option>
                        </Select>
                      </div>
                    </div>
                  </div>

                  {/* Section 2: Behavior */}
                  <div>
                    <h3 className="text-sm font-semibold text-accent uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-accent/50"></span> Behavior Preferences
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="space-y-2">
                        <Label>Preferred Category</Label>
                        <Select name="preferred_category" value={formData.preferred_category} onChange={handleInputChange}>
                          <option value="electronics">Electronics</option>
                          <option value="clothing">Clothing</option>
                          <option value="food">Food</option>
                          <option value="home">Home</option>
                          <option value="sports">Sports</option>
                          <option value="beauty">Beauty</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Device Type</Label>
                        <Select name="device_type" value={formData.device_type} onChange={handleInputChange}>
                          <option value="mobile">Mobile</option>
                          <option value="desktop">Desktop</option>
                          <option value="tablet">Tablet</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Payment Method</Label>
                        <Select name="payment_method" value={formData.payment_method} onChange={handleInputChange}>
                          <option value="card">Credit Card</option>
                          <option value="sbp">SBP / Fast Pay</option>
                          <option value="wallet">Digital Wallet</option>
                          <option value="cash_on_delivery">Cash on Delivery</option>
                        </Select>
                      </div>
                    </div>
                  </div>

                  {/* Section 3: Engagement Metrics */}
                  <div>
                    <h3 className="text-sm font-semibold text-emerald-400 uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-emerald-400/50"></span> Engagement & History
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="space-y-2">
                        <Label>Days Registered</Label>
                        <Input type="number" name="days_since_registration" min={1} required value={formData.days_since_registration} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Total Orders</Label>
                        <Input type="number" name="total_orders" min={0} required value={formData.total_orders} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Total Spent (RUB)</Label>
                        <Input type="number" name="total_spent" min={0} required value={formData.total_spent} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Avg Order Value</Label>
                        <Input type="number" name="avg_order_value" min={0} required value={formData.avg_order_value} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Days Since Last Order</Label>
                        <Input type="number" name="last_order_days_ago" min={1} required value={formData.last_order_days_ago} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Categories Bought</Label>
                        <Input type="number" name="num_categories_bought" min={1} max={6} required value={formData.num_categories_bought} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Returns Count</Label>
                        <Input type="number" name="num_returns" min={0} required value={formData.num_returns} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Support Tickets</Label>
                        <Input type="number" name="support_tickets" min={0} required value={formData.support_tickets} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Discount Usage (0-1)</Label>
                        <Input type="number" name="discount_usage_rate" min={0} max={1} step={0.01} required value={formData.discount_usage_rate} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Sessions (30 days)</Label>
                        <Input type="number" name="session_count_30d" min={0} required value={formData.session_count_30d} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Page Views (30 days)</Label>
                        <Input type="number" name="page_views_30d" min={0} required value={formData.page_views_30d} onChange={handleInputChange} />
                      </div>
                    </div>
                  </div>

                </CardContent>
              </Card>

              <div className="mt-6 flex justify-end">
                <Button type="submit" size="lg" className="w-full sm:w-auto" isLoading={predictMutation.isPending} disabled={!isModelReady}>
                  <Play className="w-5 h-5 mr-2 fill-current" />
                  Run Prediction Model
                </Button>
              </div>
            </form>
          </div>

          {/* Right Column: Results */}
          <div className="lg:col-span-4">
            <div className="sticky top-28 space-y-6">
              <AnimatePresence mode="wait">
                {prediction ? (
                  <motion.div
                    key="result"
                    initial={{ opacity: 0, scale: 0.95, y: 20 }}
                    animate={{ opacity: 1, scale: 1, y: 0 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ type: "spring", bounce: 0.4 }}
                  >
                    <Card className="overflow-hidden border-t-4" style={{ 
                      borderTopColor: prediction.risk_level === 'high' ? 'var(--color-destructive)' : 
                                      prediction.risk_level === 'medium' ? 'var(--color-warning)' : 
                                      'var(--color-success)' 
                    }}>
                      <CardContent className="p-8 flex flex-col items-center text-center relative">
                        {/* Background glow based on risk */}
                        <div className="absolute inset-0 opacity-10 pointer-events-none" style={{
                          background: `radial-gradient(circle at 50% 30%, ${
                            prediction.risk_level === 'high' ? 'var(--color-destructive)' : 
                            prediction.risk_level === 'medium' ? 'var(--color-warning)' : 
                            'var(--color-success)'
                          }, transparent 70%)`
                        }} />

                        <h3 className="text-xl font-display font-bold text-foreground mb-8">Churn Analysis</h3>
                        
                        <Gauge 
                          value={prediction.churn_probability * 100} 
                          color={
                            prediction.risk_level === 'high' ? 'hsl(var(--destructive))' : 
                            prediction.risk_level === 'medium' ? 'hsl(var(--warning))' : 
                            'hsl(var(--success))'
                          } 
                        />

                        <div className="mt-8 space-y-4 w-full">
                          <div className={`py-3 px-4 rounded-xl flex items-center justify-center gap-2 border font-bold tracking-wide uppercase text-sm ${
                            prediction.risk_level === 'high' ? 'bg-destructive/10 text-destructive border-destructive/20' : 
                            prediction.risk_level === 'medium' ? 'bg-warning/10 text-warning border-warning/20' : 
                            'bg-success/10 text-success border-success/20'
                          }`}>
                            {prediction.risk_level === 'high' && <AlertOctagon className="w-5 h-5" />}
                            {prediction.risk_level === 'medium' && <AlertTriangle className="w-5 h-5" />}
                            {prediction.risk_level === 'low' && <CheckCircle2 className="w-5 h-5" />}
                            {prediction.risk_level} Risk Profile
                          </div>

                          <div className="bg-secondary/50 rounded-xl p-4 text-sm text-left text-muted-foreground border border-white/5">
                            <p className="mb-2"><strong>Recommendation:</strong></p>
                            {prediction.risk_level === 'high' && (
                              <p className="text-destructive/90">Immediate intervention required. Offer personalized discounts and proactive customer support outreach.</p>
                            )}
                            {prediction.risk_level === 'medium' && (
                              <p className="text-warning/90">Monitor closely. Add to standard retention email campaigns highlighting premium features.</p>
                            )}
                            {prediction.risk_level === 'low' && (
                              <p className="text-success/90">Customer is stable. Focus on upsell and cross-sell opportunities rather than retention.</p>
                            )}
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  </motion.div>
                ) : (
                  <motion.div
                    key="empty"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <Card className="border-dashed border-2 border-border/50 bg-transparent shadow-none">
                      <CardContent className="flex flex-col items-center justify-center text-center p-12 h-[480px]">
                        <div className="w-20 h-20 rounded-full bg-secondary flex items-center justify-center mb-6">
                          <CreditCard className="w-8 h-8 text-muted-foreground opacity-50" />
                        </div>
                        <h3 className="text-xl font-display font-semibold text-foreground mb-2">Awaiting Data</h3>
                        <p className="text-sm text-muted-foreground max-w-[250px]">
                          Fill in the customer profile and run the model to generate a churn prediction.
                        </p>
                      </CardContent>
                    </Card>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </div>

        {/* Bottom Section: Model Info */}
        <div className="mt-8">
          <ModelInfoPanel />
        </div>
      </main>
    </div>
  );
}
